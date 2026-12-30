#!/usr/bin/env bash
# From an otherwise unmodified, original F4 working tree, on a reserved GPU.
set -euo pipefail
umask 077
[[ $# == 5 && $1 =~ ^[0-9]+$ && $2 =~ ^(bank|target)$ && $3 =~ ^(q4|q8|o3|nd)$ && $4 == /* && $5 == /* ]]
here=$(cd "$(dirname "$0")" && pwd)
[[ -f native_run.py && -f "$4/pins/r500/READY.json" ]]
export RSI_NODE_CACHE="${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}"
[[ $(realpath "$NATIVE_ENV") == "$RSI_NODE_CACHE/"* && -x "$NATIVE_ENV/bin/python" ]]
base=Qwen3-4B-Base
export INA_F_SIZE=4 INA_ARM=F4
case "$3" in
 o3) base=OctoThinker-3B-Hybrid-Base; test -s octo_base.py ;;
 q8) base=Qwen3-8B-Base; export INA_F_SIZE=8 ;;
 nd) export INA_ARM=F4ND; [[ $2 == bank ]] ;;
esac
export INA_MODEL="$RSI_NODE_CACHE/models/$base"
test -s "$INA_MODEL/model.safetensors.index.json"
export TMPDIR="$RSI_NODE_CACHE/tmp"
mkdir -p "$TMPDIR" "$5/$2-$3"
job="$5/$2-$3"
if [[ $2 == target ]]; then
    [[ ${X39_SEED:-} =~ ^390[123]$ ]]
    job="$job/$X39_SEED"
    mkdir -p "$job"
fi
exec 9>"$job/job.lock"
flock -n 9
exec 8>"/tmp/field-q3-$UID-$1.lock"
flock -n 8
uuid=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)
busy=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ $uuid == GPU-* && -z $busy ]]
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT PYTHONOPTIMIZE PYTHONHOME INA_ERDOS_40G INA_H_WARM INA_H_FORK_ROUND
export PATH="$NATIVE_ENV/bin:$PATH" PYTHONPATH="$PWD" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${INA_DEVICE:-$1}" INA_EXPECTED_UUID="$uuid"
export INA_NATIVE=1 VLLM_USE_V1=0 PYTHONHASHSEED=17 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export RSI_MAX_LORAS=3 RSI_TOKEN_ONLY=1 RSI_REUSE_BATCH=1 INA_BENCH=crux
exec "$NATIVE_ENV/bin/python" -u "$here/$2.py" "$3" "$4" "$5"
