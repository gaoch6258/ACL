#!/usr/bin/env bash
set -euo pipefail
umask 077
if [[ $# -ne 5 ]]; then
    echo "usage: $0 GPU_INDEX MODEL_DIR OUTPUT_ROOT trial|formal ROUND_LIMIT" >&2
    exit 2
fi
gpu=$1
export INA_MODEL="$(realpath "$2")"
stage=$4
limit=$5
[[ $gpu =~ ^[0-9]+$ && $limit =~ ^[0-9]+$ ]]
case $stage in
    trial) ((limit>0 && limit<500)) ;;
    formal) [[ $limit == 0 ]] ;;
    *) exit 2 ;;
esac
mkdir -p "$3/$stage"
out=$(realpath "$3/$stage")
cd "$(dirname "$0")"
export INA_BENCH="${INA_BENCH:-crux}"
case "$INA_BENCH" in
    omega6) test -f data/omega/test_in.jsonl ;;
    knights|crux|erdos) test -f "data/$INA_BENCH/test.jsonl" ;;
    trip|fill) test -f "data/$INA_BENCH.test" ;;
    *) exit 2 ;;
esac
test -f "$INA_MODEL/config.json"
test ! -e "$out/DONE"
exec 9>"$out/ina.lock"
flock -n 9
unset PYTHONPATH PYTHONHOME RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT TORCHELASTIC_USE_AGENT_STORE
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONHASHSEED=17 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_V1=0
export RSI_MAX_LORAS=3 RSI_TOKEN_ONLY=0 RSI_REUSE_BATCH=1
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -n $uuid && -z $busy ]] || { echo "GPU $gpu unavailable" >&2; exit 1; }
export INA_EXPECTED_UUID="$uuid"
exec python -u set_run.py "$stage" "$limit" "$out"
