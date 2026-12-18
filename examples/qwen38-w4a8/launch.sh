#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_PATH:?Set MODEL_PATH to the local Qwen3.8 Flash Next Mixed W4A8 checkpoint}"
: "${HIP_VISIBLE_DEVICES:?Set HIP_VISIBLE_DEVICES to the physical card indices for this role}"
case "${1:-}" in
    prefill)
        size=2
        port=28927
        role_args=(
            --mamba-max-states-per-path 2 --mamba-full-memory-ratio 0.5
            --prefill-max-requests 1 --enable-prefill-delayer
            --prefill-delayer-max-delay-passes 100000
            --prefill-delayer-queue-min-ratio 0 --prefill-delayer-max-delay-ms 500
        )
        ;;
    decode)
        size=4
        port=28937
        role_args=(
            --cuda-graph-max-bs-decode 8 --speculative-algorithm EAGLE
            --speculative-num-steps 3 --speculative-eagle-topk 1
            --speculative-num-draft-tokens 4 --no-enable-tp-lm-head-all-to-all
            --enable-linear-replayssm-spec
        )
        ;;
    *) echo "Usage: $0 {prefill|decode} [extra server args...]" >&2; exit 2 ;;
esac
mode=$1
shift
port=${PORT:-$port}
python_bin=${PYTHON_BIN:-python3}
nodes=$("$python_bin" -S "$(dirname "$0")/numa_nodes.py" "$HIP_VISIBLE_DEVICES" "$size" "${NUMA_NODES:-}")
read -ra numa <<< "$nodes"
echo "mode=$mode cards=$HIP_VISIBLE_DEVICES numa=$nodes pin=${SGLANG_PLE_PIN_MEMORY:-auto}" >&2
export HCU_ADAPTER_HOST=sglang SGLANG_PLUGINS=hcu
exec "$python_bin" -m hcu_sglang.launch_server \
    --model-path "$MODEL_PATH" --trust-remote-code \
    --quantization slimquant_w4a8_marlin --dtype bfloat16 \
    --tp-size "$size" --attn-dp-size "$size" --ep-size "$size" \
    --numa-node "${numa[@]}" --ple-offload-embedding \
    --moe-runner-backend triton --speculative-moe-runner-backend triton \
    --custom-all-reduce-backend aiter --kv-cache-dtype fp8_e5m2 \
    --attention-backend fa3 --page-size 64 --mamba-radix-cache-strategy extra_buffer \
    --cuda-graph-backend-prefill disabled --context-length 16384 \
    --max-total-tokens 65536 --chunked-prefill-size 8192 --max-prefill-tokens 8192 \
    --max-running-requests 16 --mem-fraction-static 0.75 --random-seed 388744131 \
    --host "${HOST:-127.0.0.1}" --port "$port" --nccl-port "${NCCL_PORT:-$((port + 4))}" \
    --disaggregation-mode "$mode" --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port "${BOOTSTRAP_PORT:-$((port + 2))}" \
    "${role_args[@]}" "$@"
