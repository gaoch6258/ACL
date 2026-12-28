#!/usr/bin/env bash
# Call from the verified node cache environment, on an allocated idle GPU.
set -euo pipefail
umask 077
[[ $# == 5 && $1 =~ ^[0-9]+$ && $2 == /* && $3 == /* && $4 == /* && $5 == /* ]]
script="$(cd "$(dirname "$0")" && pwd)/endpoint.py"

export RSI_NODE_CACHE="${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}"
[[ $(realpath "$NATIVE_ENV") == "$RSI_NODE_CACHE/"* && -x "$NATIVE_ENV/bin/python" ]]
[[ -s "$2/pins/r100/READY.json" && -s "$3/pins/r100/READY.json" && -s "$2/pins/r500/READY.json" && -s "$4/pins/r500/READY.json" ]]
unset INA_ERDOS_40G INA_H_WARM INA_H_FORK_ROUND
export TMPDIR="$RSI_NODE_CACHE/tmp"
mkdir -p "$TMPDIR" "$5"
exec 9>"$5/paired.lock"
flock -n 9
exec 8>"/tmp/field-q3-$UID-$1.lock"
flock -n 8
uuid=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)
busy=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ $uuid == GPU-* && -z $busy ]]
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT PYTHONOPTIMIZE PYTHONHOME
export PATH="$NATIVE_ENV/bin:$PATH" PYTHONPATH="$PWD" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${INA_DEVICE:-$1}" INA_EXPECTED_UUID="$uuid"
export INA_NATIVE=1 VLLM_USE_V1=0 PYTHONHASHSEED=17 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export RSI_MAX_LORAS=3 RSI_TOKEN_ONLY=1 RSI_REUSE_BATCH=1
"$NATIVE_ENV/bin/python" -u "$script" "$2" "$3" "$4" "$5"
