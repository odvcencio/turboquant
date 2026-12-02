#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
IMAGE_TAG="turboquant/hf-bench:local"
HF_CACHE="$HOME/.cache/huggingface"
OUT_DIR="$REPO_ROOT/tmp/hybrid-bench"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="$OUT_DIR/$STAMP"
MAX_LENGTH="${MAX_LENGTH:-2048}"
STRIDE="${STRIDE:-512}"
MULTI_BITS="${MULTI_BITS:-3,4,8}"
MAX_TOKENS="${MAX_TOKENS:-0}"

# HF token: mount if available
HF_TOKEN_FILE=""
for candidate in "$HF_CACHE/token" "$HOME/.config/huggingface/token" "$HOME/.huggingface/token"; do
    if [[ -r "$candidate" ]]; then
        HF_TOKEN_FILE="$candidate"
        break
    fi
done

mkdir -p "$OUT_DIR"

# --- Benchmark matrix ---
declare -A MODELS
MODELS[qwen35-9b]="--model Qwen/Qwen3.5-9B-Base --load-in-8bit --device-map auto"
MODELS[gemma4-e4b]="--model google/gemma-4-E4B --load-in-8bit --device-map auto"
MODELS[nemotron-cascade2]="--model chankhavu/Nemotron-Cascade-2-30B-A3B-AWQ-INT4 --device-map auto --dtype bfloat16"

declare -A MEM_LIMITS
MEM_LIMITS[qwen35-9b]="20g"
MEM_LIMITS[gemma4-e4b]="20g"
MEM_LIMITS[nemotron-cascade2]="22g"

run_bench() {
    local name="$1"
    local model_args="$2"
    local mem_limit="$3"
    local log_file="$OUT_DIR/${name}.log"

    echo "=== Running $name (mem=$mem_limit) ==="

    TOKEN_ARGS=()
    if [[ -n "$HF_TOKEN_FILE" ]]; then
        TOKEN_ARGS=(--mount "type=bind,src=$HF_TOKEN_FILE,dst=/root/.cache/huggingface/token,readonly")
    fi
    if [[ -n "${HF_TOKEN:-}" ]]; then
        TOKEN_ARGS+=(-e "HF_TOKEN=$HF_TOKEN")
    fi

    MAX_TOKENS_ARG=""
    if [[ "$MAX_TOKENS" -gt 0 ]]; then
        MAX_TOKENS_ARG="--max-tokens $MAX_TOKENS"
    fi

    docker run --rm \
        --gpus all \
        --memory "$mem_limit" \
        --memory-swap "$mem_limit" \
        --shm-size 2g \
        --mount "type=bind,src=$REPO_ROOT,dst=/workspace" \
        --mount "type=bind,src=$HF_CACHE,dst=/root/.cache/huggingface" \
        "${TOKEN_ARGS[@]}" \
        -e "HF_HOME=/root/.cache/huggingface" \
        "$IMAGE_TAG" \
        python3 -u scripts/tqkv_perplexity.py \
            $model_args \
            --multi-bits "$MULTI_BITS" \
            --max-length "$MAX_LENGTH" \
            --stride "$STRIDE" \
            $MAX_TOKENS_ARG \
            --out "/workspace/tmp/hybrid-bench/$STAMP/${name}.json" \
        2>&1 | tee "$log_file"

    exit_code=${PIPESTATUS[0]}
    echo "--- $name exit_code=$exit_code ---"

    if [[ "$exit_code" -eq 137 ]]; then
        echo "OOM KILLED: $name" | tee -a "$OUT_DIR/summary.txt"
    elif [[ "$exit_code" -ne 0 ]]; then
        echo "FAILED ($exit_code): $name" | tee -a "$OUT_DIR/summary.txt"
    else
        echo "OK: $name" | tee -a "$OUT_DIR/summary.txt"
    fi

    return "$exit_code"
}

# Build image
docker build -t "$IMAGE_TAG" -f "$SCRIPT_DIR/docker/Dockerfile.hf-bench" "$SCRIPT_DIR/docker/"

# Run benchmarks sequentially (only one model on GPU at a time)
FAILED=0
for name in qwen35-9b gemma4-e4b nemotron-cascade2; do
    run_bench "$name" "${MODELS[$name]}" "${MEM_LIMITS[$name]}" || FAILED=$((FAILED + 1))
done

# Aggregate results
echo ""
echo "=== Benchmark complete ==="
echo "Results: $OUT_DIR"
echo "Failed: $FAILED/3"
cat "$OUT_DIR/summary.txt"

# Create summary.json from individual results
python3 -c "
import json, glob, sys
results = []
for f in sorted(glob.glob('$OUT_DIR/*.json')):
    if 'summary' in f:
        continue
    with open(f) as fh:
        data = json.load(fh)
        if isinstance(data, list):
            results.extend(data)
        else:
            results.append(data)
with open('$OUT_DIR/summary.json', 'w') as fh:
    json.dump(results, fh, indent=2)
print(json.dumps(results, indent=2))
" 2>/dev/null || echo "Warning: could not generate summary.json"
