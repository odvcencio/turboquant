#!/usr/bin/env python3
"""Measure perplexity with and without TurboQuant KV cache quantization.

Loads a HuggingFace model, runs it on wikitext-2, and compares baseline
perplexity against perplexity with quantize→dequantize applied to KV tensors
at each attention layer.

The quantization reimplements the TurboQuant MSE-optimal scalar quantization
path: normalize → random orthogonal rotation (Hadamard) → snap to MSE-optimal
centroids → inverse rotate → rescale. This captures the dominant quantization
error for both keys and values.

For keys, TurboQuant uses (key_bits - 1) bits for the MSE stage plus 1 bit
for QJL signs. This script tests the MSE round-trip at (key_bits - 1) bits,
which gives a slightly optimistic estimate (omits QJL approximation noise).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Lloyd-Max codebook on the Beta distribution (matches Go codebook.go)
# ---------------------------------------------------------------------------

def beta_pdf(x: float, dim: int) -> float:
    """PDF of a coordinate on the unit hypersphere S^{d-1}."""
    if x <= -1 or x >= 1:
        return 0.0
    d = float(dim)
    lg_d2 = math.lgamma(d / 2)
    lg_dm12 = math.lgamma((d - 1) / 2)
    log_norm = lg_d2 - 0.5 * math.log(math.pi) - lg_dm12
    exponent = (d - 3) / 2
    log_body = exponent * math.log(1 - x * x)
    return math.exp(log_norm + log_body)


def simpson_integrate(f, a: float, b: float, n: int = 10000) -> float:
    if n % 2 != 0:
        n += 1
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        x = a + i * h
        s += (4 if i % 2 else 2) * f(x)
    return s * h / 3


def compute_codebook(dim: int, bit_width: int):
    """Compute MSE-optimal centroids and boundaries (Lloyd-Max)."""
    k = 1 << bit_width
    centroids = np.array([-1 + (2 * i + 1) / k for i in range(k)], dtype=np.float64)
    centroids.sort()
    boundaries = np.zeros(k - 1, dtype=np.float64)

    pdf = lambda x: beta_pdf(x, dim)

    for _ in range(200):
        for i in range(k - 1):
            boundaries[i] = (centroids[i] + centroids[i + 1]) / 2

        max_delta = 0.0
        for i in range(k):
            lo = -1.0 if i == 0 else boundaries[i - 1]
            hi = 1.0 if i == k - 1 else boundaries[i]
            num = simpson_integrate(lambda x: x * pdf(x), lo, hi)
            den = simpson_integrate(pdf, lo, hi)
            new_c = num / den if den > 1e-30 else (lo + hi) / 2
            max_delta = max(max_delta, abs(new_c - centroids[i]))
            centroids[i] = new_c

        if max_delta < 1e-10:
            break

    return centroids.astype(np.float32), boundaries.astype(np.float32)


_codebook_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def cached_codebook(dim: int, bit_width: int):
    key = (dim, bit_width)
    if key not in _codebook_cache:
        _codebook_cache[key] = compute_codebook(dim, bit_width)
    return _codebook_cache[key]


# ---------------------------------------------------------------------------
# Hadamard rotation (matches Go rotation_backend.go)
# ---------------------------------------------------------------------------

def fwht_normalized_inplace(x: np.ndarray):
    """Fast Walsh-Hadamard Transform, normalized by 1/sqrt(n)."""
    n = len(x)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                a = x[j]
                b = x[j + h]
                x[j] = a + b
                x[j + h] = a - b
        h *= 2
    x /= math.sqrt(n)


def highest_power_of_two_le(v: int) -> int:
    p = 1
    while p * 2 <= v:
        p *= 2
    return p


def hadamard_blocks(dim: int):
    blocks = []
    offset = 0
    remaining = dim
    while remaining > 0:
        size = highest_power_of_two_le(remaining)
        blocks.append((offset, size))
        offset += size
        remaining -= size
    return blocks


class HadamardRotation:
    def __init__(self, dim: int, seed: int):
        rng = np.random.RandomState(self._go_seed_to_numpy(seed))
        self.dim = dim
        self.perm = rng.permutation(dim)
        self.signs1 = np.where(rng.randint(0, 2, dim) == 0, -1.0, 1.0).astype(np.float32)
        self.signs2 = np.where(rng.randint(0, 2, dim) == 0, -1.0, 1.0).astype(np.float32)
        self.blocks = hadamard_blocks(dim)

    @staticmethod
    def _go_seed_to_numpy(seed: int) -> int:
        """Convert Go's int64 seed to a numpy-compatible uint32 seed."""
        return abs(seed) % (2**31)

    def apply(self, src: np.ndarray) -> np.ndarray:
        work = np.zeros(self.dim, dtype=np.float32)
        for i, p in enumerate(self.perm):
            work[i] = src[p] * self.signs1[i]
        for offset, size in self.blocks:
            fwht_normalized_inplace(work[offset:offset + size])
        dst = np.zeros(self.dim, dtype=np.float32)
        for i, p in enumerate(self.perm):
            dst[p] = work[i] * self.signs2[i]
        return dst

    def apply_inverse(self, src: np.ndarray) -> np.ndarray:
        work = np.zeros(self.dim, dtype=np.float32)
        for i, p in enumerate(self.perm):
            work[i] = src[p] * self.signs2[i]
        for offset, size in self.blocks:
            fwht_normalized_inplace(work[offset:offset + size])
        dst = np.zeros(self.dim, dtype=np.float32)
        for i, p in enumerate(self.perm):
            dst[p] = work[i] * self.signs1[i]
        return dst


# ---------------------------------------------------------------------------
# Vectorized quantize/dequantize round-trip (PyTorch, operates on batches)
# ---------------------------------------------------------------------------

class TurboQuantRoundTrip:
    """Quantize → dequantize round-trip for a batch of vectors.

    Uses MSE-optimal scalar quantization through a random Hadamard rotation,
    matching TurboQuant's Go implementation.
    """

    def __init__(self, dim: int, bit_width: int, seed: int):
        self.dim = dim
        self.bit_width = bit_width
        centroids_np, boundaries_np = cached_codebook(dim, bit_width)
        self.centroids = torch.from_numpy(centroids_np)  # [k]
        self.boundaries = torch.from_numpy(boundaries_np)  # [k-1]
        self.rotation = HadamardRotation(dim, seed)

        # Precompute rotation as dense matrix for batch operation
        eye = np.eye(dim, dtype=np.float32)
        rot_matrix = np.zeros((dim, dim), dtype=np.float32)
        for i in range(dim):
            rot_matrix[i] = self.rotation.apply(eye[i])
        self.rot_fwd = torch.from_numpy(rot_matrix)  # [dim, dim]
        self.rot_inv = self.rot_fwd.T.contiguous()  # Orthogonal → inverse = transpose

    def round_trip(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize and dequantize a tensor of shape [..., dim].

        Returns a tensor of the same shape with quantization noise applied.
        """
        device = x.device
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.dim).float()

        # 1. Compute norms
        norms = x_flat.norm(dim=1, keepdim=True).clamp(min=1e-12)

        # 2. Normalize to unit norm
        x_normed = x_flat / norms

        # 3. Rotate
        rot_fwd = self.rot_fwd.to(device)
        x_rotated = x_normed @ rot_fwd.T

        # 4. Snap each coordinate to nearest centroid
        centroids = self.centroids.to(device)
        boundaries = self.boundaries.to(device)

        # Use searchsorted on boundaries to find bucket index
        indices = torch.searchsorted(boundaries, x_rotated.contiguous())
        x_quantized = centroids[indices]

        # 5. Inverse rotate
        rot_inv = self.rot_inv.to(device)
        x_reconstructed = x_quantized @ rot_inv.T

        # 6. Rescale by original norms
        x_out = x_reconstructed * norms

        return x_out.reshape(orig_shape).to(x.dtype)


# ---------------------------------------------------------------------------
# Profile loading (reads tqkvprofile JSON)
# ---------------------------------------------------------------------------

def load_layer_configs(profile_path: str, profile_set: str, total_layers: int):
    """Load per-layer bit configs from a tqkvprofile bundle JSON."""
    with open(profile_path) as f:
        data = json.load(f)

    reports = data.get("reports", [data] if "profiles" in data else [])
    target = None
    for r in reports:
        if r.get("profile_set", "all") == profile_set:
            target = r
            break
    if target is None:
        target = reports[0]

    profiled = {}
    for p in target.get("profiles", []):
        layer = p["layer"]
        profiled[layer] = (p["key_bits"], p["value_bits"])

    # Nearest-neighbor expansion
    profiled_ids = sorted(profiled.keys())
    configs = {}
    for layer in range(total_layers):
        if layer in profiled:
            configs[layer] = profiled[layer]
        else:
            best = profiled_ids[0]
            best_dist = abs(layer - best)
            for pid in profiled_ids[1:]:
                d = abs(layer - pid)
                if d < best_dist:
                    best = pid
                    best_dist = d
            configs[layer] = profiled[best]

    return configs


# ---------------------------------------------------------------------------
# Perplexity measurement
# ---------------------------------------------------------------------------

def measure_perplexity(
    model,
    tokenizer,
    dataset_text: str,
    max_length: int,
    stride: int,
    device: str,
    quantizers: dict[int, tuple[TurboQuantRoundTrip, TurboQuantRoundTrip]] | None = None,
) -> float:
    """Measure perplexity on a text corpus.

    If quantizers is provided, applies quantize→dequantize to K/V at each
    layer during the forward pass.
    """
    encodings = tokenizer(dataset_text, return_tensors="pt")
    input_ids = encodings.input_ids.to(device)
    seq_len = input_ids.size(1)

    nlls = []
    total_tokens = 0
    hooks = []

    if quantizers is not None:
        # Install hooks on k_proj/v_proj at each attention layer
        decoder_layers = get_decoder_layers(model)
        model_config = getattr(model, "config", None)
        # Use text_config for multimodal models (e.g. Qwen3.5)
        hook_config = getattr(model_config, "text_config", model_config)
        for layer_idx, layer_module in enumerate(decoder_layers):
            if layer_idx not in quantizers:
                continue
            key_rt, value_rt = quantizers[layer_idx]
            layer_hooks = install_kv_hook(layer_module, key_rt, value_rt, model_config=hook_config)
            hooks.extend(layer_hooks)

        if quantizers is not None and len(hooks) == 0:
            print("WARNING: No KV hooks were installed. Model may use fused/quantized layers that bypass k_proj/v_proj.", file=sys.stderr)

    try:
        with torch.no_grad():
            prev_end = 0
            for begin in range(0, seq_len - 1, stride):
                end = min(begin + max_length, seq_len)
                input_slice = input_ids[:, begin:end]

                target_start = max(begin, prev_end) - begin
                outputs = model(input_slice)
                logits = outputs.logits

                # Cross-entropy on the target portion only
                shift_logits = logits[:, target_start:-1, :].contiguous()
                shift_labels = input_slice[:, target_start + 1:].contiguous()

                loss = torch.nn.functional.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="sum",
                )
                n_tokens = shift_labels.numel()
                nlls.append(loss.item())
                total_tokens += n_tokens
                prev_end = end

                if end >= seq_len:
                    break
    finally:
        for h in hooks:
            h.remove()

    return math.exp(sum(nlls) / total_tokens)


def get_decoder_layers(model):
    """Extract the list of decoder layers from a HuggingFace model."""
    candidates = [
        getattr(getattr(model, "model", None), "layers", None),
        getattr(model, "layers", None),
        getattr(getattr(model, "transformer", None), "h", None),
        # Multimodal models: model.model.language_model.layers (Gemma 4)
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
    ]
    for layers in candidates:
        if layers is not None:
            return list(layers)
    raise RuntimeError("Could not find decoder layers in model")


def install_kv_hook(layer_module, key_rt: TurboQuantRoundTrip, value_rt: TurboQuantRoundTrip, model_config=None):
    """Install forward hooks on k_proj and v_proj linear layers.

    These hooks quantize→dequantize the K/V projections BEFORE the attention
    dot product, ensuring the quantization noise actually affects the output.
    """
    attn = None
    for name in ["self_attn", "attn", "attention"]:
        attn = getattr(layer_module, name, None)
        if attn is not None:
            break
    if attn is None:
        return []

    hooks = []

    k_proj = getattr(attn, "k_proj", None)
    v_proj = getattr(attn, "v_proj", None)
    qkv_proj = getattr(attn, "qkv_proj", None)

    if k_proj is not None and v_proj is not None:
        # Separate K/V projections (Llama, Qwen, Gemma)
        def k_hook(module, args, output, _rt=key_rt):
            return _rt.round_trip(output)
        hooks.append(k_proj.register_forward_hook(k_hook))

        def v_hook(module, args, output, _rt=value_rt):
            return _rt.round_trip(output)
        hooks.append(v_proj.register_forward_hook(v_hook))

    elif qkv_proj is not None:
        # Fused QKV projection (Phi). Split output into Q/K/V, quantize K and V.
        cfg = model_config or getattr(attn, "config", None) or getattr(layer_module, "config", None)

        if cfg is not None:
            num_heads = getattr(cfg, "num_attention_heads", 32)
            num_kv_heads = getattr(cfg, "num_key_value_heads", num_heads)
            h_dim = getattr(cfg, "hidden_size", 4096) // num_heads
            q_size = num_heads * h_dim
            kv_size = num_kv_heads * h_dim

            def qkv_hook(module, args, output, _key_rt=key_rt, _val_rt=value_rt,
                         _q_size=q_size, _kv_size=kv_size):
                q = output[..., :_q_size]
                k = output[..., _q_size:_q_size + _kv_size]
                v = output[..., _q_size + _kv_size:]
                k = _key_rt.round_trip(k)
                v = _val_rt.round_trip(v)
                return torch.cat([q, k, v], dim=-1)

            hooks.append(qkv_proj.register_forward_hook(qkv_hook))

    return hooks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HuggingFace model id")
    parser.add_argument("--profile", default="", help="Path to tqkvprofile bundle JSON (optional if --bits is set)")
    parser.add_argument("--bits", type=int, default=0, help="Uniform bit-width for all layers (overrides --profile)")
    parser.add_argument("--profile-set", default="last", help="Profile set to use")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--load-in-8bit", action="store_true", help="Load model in 8-bit quantization to save VRAM")
    parser.add_argument("--out", help="Path to write JSON results")
    parser.add_argument("--dataset", default="wikitext", help="Dataset name")
    parser.add_argument("--split", default="test", help="Dataset split")
    parser.add_argument("--max-tokens", type=int, default=0, help="Truncate dataset to first N tokens (0=full)")
    parser.add_argument("--device-map", default="", help="Device map for model placement (auto, cuda, cpu). Overrides --device for model loading.")
    parser.add_argument("--max-gpu-mem", default="", help="Max GPU memory for device_map=auto (e.g. '12GiB'). Forces CPU offload for the rest.")
    parser.add_argument("--multi-bits", default="", help="Comma-separated bit widths to sweep (e.g. '3,4,8'). Runs baseline once, quantized at each.")
    args = parser.parse_args()

    print(f"Loading {args.model}...", file=sys.stderr)
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    from datasets import load_dataset

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "auto": torch.float16 if args.device != "cpu" else torch.float32,
    }
    dtype = dtype_map[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    device_map = args.device_map if args.device_map else args.device
    load_kwargs = {"device_map": device_map, "trust_remote_code": True}
    if args.max_gpu_mem:
        load_kwargs["max_memory"] = {0: args.max_gpu_mem, "cpu": "16GiB"}
    if args.load_in_8bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=bool(args.max_gpu_mem),
        )
    else:
        load_kwargs["torch_dtype"] = dtype

    # Try CausalLM first; fall back to loading the language_model from
    # a multimodal ConditionalGeneration model (e.g. Qwen3.5).
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    except (ValueError, KeyError):
        print("CausalLM not available, loading via AutoModel and extracting language_model...", file=sys.stderr)
        from transformers import AutoModel
        full_model = AutoModel.from_pretrained(args.model, **load_kwargs)
        model = getattr(full_model, "language_model", full_model)
    model.eval()
    infer_device = str(next(model.parameters()).device)
    print(f"Inference device: {infer_device}", file=sys.stderr)

    # Detect model geometry — handle nested text_config (e.g. Qwen3.5 multimodal)
    decoder_layers = get_decoder_layers(model)
    total_layers = len(decoder_layers)
    config = model.config
    text_config = getattr(config, "text_config", config)
    head_dim = getattr(text_config, "head_dim", None)
    if head_dim is None:
        num_heads = getattr(text_config, "num_attention_heads", 32)
        hidden_size = getattr(text_config, "hidden_size", 4096)
        head_dim = hidden_size // num_heads

    # Detect hybrid architectures (e.g. Qwen3.5 DeltaNet + full attention)
    layer_types = getattr(text_config, "layer_types", None)
    layers_block_type = None
    num_kv_shared_layers = 0
    layer_head_dims = {}
    attn_layer_indices = None
    if layer_types is not None:
        attn_layer_indices = [i for i, t in enumerate(layer_types) if t in ("full_attention", "sliding_attention")]
        n_attn = len(attn_layer_indices)
        n_linear = total_layers - n_attn
        print(f"Model: {args.model}, layers={total_layers} ({n_attn} full-attention, {n_linear} linear/DeltaNet), head_dim={head_dim}", file=sys.stderr)

    # Detect Nemotron-style hybrid (layers_block_type: mamba/moe/attention)
    layers_block_type = getattr(text_config, "layers_block_type", None)
    if layers_block_type is not None and attn_layer_indices is None:
        attn_layer_indices = [i for i, t in enumerate(layers_block_type) if t == "attention"]
        n_attn = len(attn_layer_indices)
        n_other = total_layers - n_attn
        print(f"Model: {args.model}, layers={total_layers} ({n_attn} attention, {n_other} mamba/moe), head_dim={head_dim}", file=sys.stderr)

    if attn_layer_indices is None:
        print(f"Model: {args.model}, layers={total_layers}, head_dim={head_dim}", file=sys.stderr)

    # Per-layer head_dim (Gemma 4 global_head_dim for full-attention layers)
    global_head_dim = getattr(text_config, "global_head_dim", None)
    num_kv_shared_layers = getattr(text_config, "num_kv_shared_layers", 0)

    layer_head_dims = {}
    if layer_types is not None:
        for i, lt in enumerate(layer_types):
            if lt == "full_attention" and global_head_dim:
                layer_head_dims[i] = global_head_dim
            else:
                layer_head_dims[i] = head_dim

    # Load dataset
    if args.dataset == "wikitext":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=args.split)
    else:
        ds = load_dataset(args.dataset, split=args.split)
    text = "\n\n".join(ds["text"])
    if args.max_tokens > 0:
        enc = tokenizer(text, return_tensors="pt")
        n_total = enc.input_ids.size(1)
        if n_total > args.max_tokens:
            text = tokenizer.decode(enc.input_ids[0, :args.max_tokens], skip_special_tokens=True)
            print(f"Truncated dataset from {n_total} to {args.max_tokens} tokens", file=sys.stderr)

    # Load per-layer bit configs — only for full-attention layers in hybrid models
    # (skipped when --multi-bits handles its own per-sweep configs)
    layer_configs = {}
    if not args.multi_bits:
        if args.bits > 0:
            if attn_layer_indices is not None:
                layer_configs = {i: (args.bits, args.bits) for i in attn_layer_indices}
            else:
                layer_configs = {i: (args.bits, args.bits) for i in range(total_layers)}
        elif args.profile:
            layer_configs = load_layer_configs(args.profile, args.profile_set, total_layers)
            if attn_layer_indices is not None:
                layer_configs = {k: v for k, v in layer_configs.items() if k in attn_layer_indices}

        # Exclude KV-shared layers (Nemotron-Cascade)
        if num_kv_shared_layers > 0:
            shared_start = total_layers - num_kv_shared_layers
            layer_configs = {k: v for k, v in layer_configs.items() if k < shared_start}
            print(f"Excluded {num_kv_shared_layers} KV-shared layers (>= {shared_start})", file=sys.stderr)

        print(f"Layer configs ({len(layer_configs)} layers): {layer_configs}", file=sys.stderr)

    # --- Baseline perplexity ---
    print("Measuring baseline perplexity...", file=sys.stderr)
    t0 = time.time()
    baseline_ppl = measure_perplexity(
        model, tokenizer, text, args.max_length, args.stride, infer_device
    )
    baseline_time = time.time() - t0
    print(f"Baseline PPL: {baseline_ppl:.4f} ({baseline_time:.1f}s)", file=sys.stderr)

    # --- Multi-bit sweep mode ---
    if args.multi_bits:
        bit_widths = [int(b.strip()) for b in args.multi_bits.split(",")]
        results = []
        for bits in bit_widths:
            print(f"\n--- Sweep: {bits}-bit ---", file=sys.stderr)
            if attn_layer_indices is not None:
                sweep_configs = {i: (bits, bits) for i in attn_layer_indices}
            else:
                sweep_configs = {i: (bits, bits) for i in range(total_layers)}
            if num_kv_shared_layers > 0:
                shared_start = total_layers - num_kv_shared_layers
                sweep_configs = {k: v for k, v in sweep_configs.items() if k < shared_start}

            seed = 42
            quantizers = {}
            for layer_idx, (key_bits, value_bits) in sweep_configs.items():
                key_mse_bits = key_bits - 1
                if key_mse_bits < 1:
                    key_mse_bits = 1
                ldim = layer_head_dims.get(layer_idx, head_dim)
                key_rt = TurboQuantRoundTrip(ldim, key_mse_bits, seed + layer_idx)
                value_rt = TurboQuantRoundTrip(ldim, value_bits, seed + layer_idx + 10000)
                quantizers[layer_idx] = (key_rt, value_rt)

            print(f"Measuring {bits}-bit quantized perplexity...", file=sys.stderr)
            t0 = time.time()
            quantized_ppl = measure_perplexity(
                model, tokenizer, text, args.max_length, args.stride, infer_device,
                quantizers=quantizers,
            )
            quant_time = time.time() - t0
            print(f"{bits}-bit PPL: {quantized_ppl:.4f} ({quant_time:.1f}s)", file=sys.stderr)

            delta = quantized_ppl - baseline_ppl
            delta_pct = (delta / baseline_ppl) * 100

            r = {
                "model": args.model,
                "bits": bits,
                "dataset": "wikitext-2-raw-v1" if args.dataset == "wikitext" else args.dataset,
                "split": args.split,
                "max_length": args.max_length,
                "stride": args.stride,
                "baseline_perplexity": round(baseline_ppl, 4),
                "quantized_perplexity": round(quantized_ppl, 4),
                "delta_ppl": round(delta, 4),
                "delta_pct": round(delta_pct, 2),
                "layers": total_layers,
                "head_dim": head_dim,
                "quantized_layer_count": len(sweep_configs),
                "layer_configs": [
                    {"layer": l, "key_bits": kb, "value_bits": vb}
                    for l, (kb, vb) in sorted(sweep_configs.items())
                ],
            }
            if attn_layer_indices is not None:
                r["architecture_type"] = "hybrid"
                r["full_attention_layers"] = attn_layer_indices
            if layers_block_type is not None:
                r["block_types"] = {t: layers_block_type.count(t) for t in set(layers_block_type)}
            if num_kv_shared_layers > 0:
                r["kv_shared_layers"] = num_kv_shared_layers
                r["effective_kv_layers"] = len(sweep_configs)
            results.append(r)

        output = json.dumps(results if len(results) > 1 else results[0], indent=2)
        print(output)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(output + "\n")
            print(f"wrote {args.out}", file=sys.stderr)
        return

    # --- Build quantizers (single-run mode) ---
    if args.bits > 0 or args.profile:
        seed = 42
        quantizers = {}
        for layer_idx, (key_bits, value_bits) in layer_configs.items():
            key_mse_bits = key_bits - 1  # TurboQuant uses (key_bits-1) for MSE stage
            if key_mse_bits < 1:
                key_mse_bits = 1
            ldim = layer_head_dims.get(layer_idx, head_dim)
            key_rt = TurboQuantRoundTrip(ldim, key_mse_bits, seed + layer_idx)
            value_rt = TurboQuantRoundTrip(ldim, value_bits, seed + layer_idx + 10000)
            quantizers[layer_idx] = (key_rt, value_rt)

        # --- Quantized perplexity ---
        print("Measuring quantized perplexity...", file=sys.stderr)
        t0 = time.time()
        quantized_ppl = measure_perplexity(
            model, tokenizer, text, args.max_length, args.stride, infer_device,
            quantizers=quantizers,
        )
        quant_time = time.time() - t0
        print(f"Quantized PPL: {quantized_ppl:.4f} ({quant_time:.1f}s)", file=sys.stderr)

        delta = quantized_ppl - baseline_ppl
        delta_pct = (delta / baseline_ppl) * 100

        result = {
            "model": args.model,
            "dataset": "wikitext-2-raw-v1" if args.dataset == "wikitext" else args.dataset,
            "split": args.split,
            "max_length": args.max_length,
            "stride": args.stride,
            "baseline_perplexity": round(baseline_ppl, 4),
            "quantized_perplexity": round(quantized_ppl, 4),
            "delta_ppl": round(delta, 4),
            "delta_pct": round(delta_pct, 2),
            "layers": total_layers,
            "head_dim": head_dim,
            "layer_configs": [
                {"layer": l, "key_bits": kb, "value_bits": vb}
                for l, (kb, vb) in sorted(layer_configs.items())
            ],
        }
        if attn_layer_indices is not None:
            result["architecture"] = "hybrid"
            result["full_attention_layers"] = attn_layer_indices
            result["quantized_layers"] = len(layer_configs)
            result["linear_layers"] = total_layers - len(attn_layer_indices)

        output = json.dumps(result, indent=2)
        print(output)

        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(output + "\n")
            print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
