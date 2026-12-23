#!/usr/bin/env bash
# field.sh GPU BENCH WORK_ROOT trial|formal [trial_rounds]
set -euo pipefail
umask 077
gpu=$1 bench=$2 home=$(realpath "$3") mode=$4
[[ $gpu =~ ^[0-9]+$ ]]
case "$bench" in crux|knights|erdos|omega6) ;; *) exit 2;; esac
cd "$(dirname "$0")"
model=$(realpath "$home/model")
test -s "$model/model.safetensors.index.json"
size=$(basename "$model")
case "$size" in
   Qwen3-4B-Base) tag=q3base; budget=4096; gradient=false ;;
   Qwen3-8B-Base) tag=q38base; budget=3072; gradient=true ;;
   *) exit 2;;
esac
cache=${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}
if [[ ${RSI_SHARED_ONLY:-0} != 1 ]]; then
    [[ -d "$cache" && ! -L "$cache" && -O "$cache" && -f "$cache/.rsi-base-ready" ]] || {
        echo "Prepare the verified node cache first: $cache" >&2; exit 1; }
    export RSI_NODE_CACHE="$(realpath "$cache")"
    grep -Fxq 906bfd4b4dc7f14ee4320094d8b41684abff8539 "$RSI_NODE_CACHE/.rsi-base-ready"
    export PATH="$RSI_NODE_CACHE/azr/bin:$PATH"
    export PYTHONPATH="$RSI_NODE_CACHE/overlay"
    unset PYTHONHOME
    test -x "$RSI_NODE_CACHE/azr/bin/python"
    if [[ $tag == q38base ]]; then
        grep -Fxq 49e3418fbbbca6ecbdf9608b4d22e5a407081db4 "$RSI_NODE_CACHE/.rsi-8b-ready"
    fi
    test -s "$RSI_NODE_CACHE/models/$size/model.safetensors.index.json"
    test -s "$RSI_NODE_CACHE/data/omega/test_in.jsonl"
    test -s "$RSI_NODE_CACHE/data/geometry_polygon_color/test_out.jsonl"
else
    [[ $tag == q3base ]]
    unset RSI_NODE_CACHE
    test -s data/omega/test_in.jsonl
fi
out="$home/runs/$bench/$mode"
args=()
case "$mode" in
 trial)
   [[ $5 =~ ^[1-9][0-9]?$ ]]
   args+=("run.max_rounds=$5" run.save_every=1 run.eval_limit=8 run.eval_every_questions=32)
   ;;
 formal)
   python field_check.py "$home/runs/$bench/trial" "$bench"
   args+=(run.save_every=4 run.eval_limit=0 run.eval_every_questions=1024)
   ;;
 *) exit 2;;
esac
mkdir -p "$out"
exec 9>"$home/runs/$bench/active.lock"
flock -n 9
exec 8>"/tmp/field-q3-$UID-$gpu.lock"
flock -n 8
test ! -e "$out/DONE"
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT TORCHELASTIC_USE_AGENT_STORE
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ $uuid == GPU-* && -z $busy ]] || { echo "GPU $gpu unavailable"; exit 1; }
# vLLM 0.7 parses CUDA_VISIBLE_DEVICES as integers. Verify the UUID on the
# selected logical device before model initialization.
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID
export FIELD_EXPECTED_UUID="$uuid"
export PYTHONHASHSEED=17 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_V1=0
export RSI_MAX_LORAS=1 RSI_TOKEN_ONLY=1 RSI_REUSE_BATCH=1
echo $$ > "$out/train.pid"
echo "$gpu $uuid" > "$out/gpu"
exec python -u -m rsi.train.run --config configs/mt_o1_"$bench".yaml --out "$out" \
 "name=field-a-$tag-$bench-s17" env.options.field_a=true env.options.q3base=true "policy.model=$model" \
 policy.gpu_memory_utilization=0.40 policy.train_token_budget="$budget" policy.gradient_checkpointing="$gradient" \
 policy.dtype=bf16 policy.prefix_caching=true run.question_budget=30000 run.archive_evals=true \
 propose.problem_max_tokens=384 "${args[@]}"
