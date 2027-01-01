#!/usr/bin/env bash
# Call from the verified node cache environment, on an allocated idle GPU.
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^[0-9]+$ && $2 == /* && $3 == /* && $4 == /* ]]
here=$(cd "$(dirname "$0")" && pwd)
[[ -s native_run.py && -s "$3/complete.json" ]]
export RSI_NODE_CACHE="${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}"
[[ $(realpath "$NATIVE_ENV") == "$RSI_NODE_CACHE/"* && -x "$NATIVE_ENV/bin/python" ]]
[[ -d "$2/pins" && -s "$RSI_NODE_CACHE/models/Qwen3-4B-Base/model.safetensors.index.json" ]]
unset INA_ERDOS_40G INA_H_WARM INA_H_FORK_ROUND
export TMPDIR="$RSI_NODE_CACHE/tmp"
mkdir -p "$TMPDIR" "$4"
[[ $GRID_STAGE =~ ^(40|200|400)$ && $GRID_SEED =~ ^380[123]$ && ${GRID_PART:-0} =~ ^[0-9]+$ ]]
lane="$4/r$GRID_STAGE/$GRID_SEED/part${GRID_PART:-0}"
mkdir -p "$lane"
exec 9>"$lane/gridtrain.lock"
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
export INA_F_SIZE=4 INA_ARM=F4ND INA_BENCH=crux
export INA_MODEL="$RSI_NODE_CACHE/models/Qwen3-4B-Base"
for stage in "$GRID_STAGE";do
  "$NATIVE_ENV/bin/python" -u "$here/gridtrain.py" "$2" "$3" "$4" "$stage"
done
test -s "$lane/complete.json"
