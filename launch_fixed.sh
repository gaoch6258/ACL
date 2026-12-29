#!/usr/bin/env bash
# GPU BENCH ABSOLUTE_NEW_ROOT METHOD
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^[0-9]+$ && $3 == /* && $4 =~ ^(TTRL|EMPO)$ && $2 =~ ^(crux|erdos)$ ]] || exit 2
[[ $2 == crux && $4 == TTRL && -z ${INA_TTRL_CONTINUATION:-} ]] || exit 2
gpu=$1 bench=$2 size=4 arm=$4
target="${3%/}/vote5/$arm/4b/$bench/seed-17"
export INA_TRAIN_SEED=17
cd "$(dirname "$0")"
mkdir -p "$target/logs"
home=$(realpath "$target")
export RSI_NODE_CACHE="${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}"
unset INA_ERDOS_40G INA_24GB
export INA_F_SIZE="$size"
export INA_MODEL="$RSI_NODE_CACHE/models/Qwen3-${size}B-Base"
[[ -s "$INA_MODEL/model.safetensors.index.json" && -x "$NATIVE_ENV/bin/python" ]]
[[ $(realpath "$NATIVE_ENV") == "$RSI_NODE_CACHE/"* ]]
exec 9>"$home/active.lock"
flock -n 9
exec 8>"/tmp/field-q3-$UID-$gpu.lock"
flock -n 8
test ! -e "$home/formal/DONE"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
busy=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ $uuid == GPU-* && -z $busy ]] || { echo "GPU $gpu unavailable"; exit 1; }
unset RANK WORLD_SIZE LOCAL_RANK MASTER_ADDR MASTER_PORT TORCHELASTIC_USE_AGENT_STORE
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE INA_FIELD INA_FAMILY INA_OMEGA_VERSION INA_SCHEME
export PATH="$NATIVE_ENV/bin:$PATH" CUDA_VISIBLE_DEVICES="${INA_DEVICE:-$gpu}" CUDA_DEVICE_ORDER=PCI_BUS_ID
export INA_EXPECTED_UUID="$uuid" INA_NATIVE=1 INA_ARM="$arm" INA_BENCH="$bench"
export PYTHONHASHSEED=17 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_USE_V1=0
export RSI_MAX_LORAS=3 RSI_TOKEN_ONLY=1 RSI_REUSE_BATCH=1
echo "$gpu $uuid $CUDA_VISIBLE_DEVICES $bench $arm" > "$home/gpu"
echo $$ >"$home/launch.pid"
phase(){ printf '%s\n' "$1" >"$home/.phase.tmp"; mv "$home/.phase.tmp" "$home/phase"; }
stage=preflight
trap 'rc=$?; if ((rc)); then phase "failed_$stage"; fi' EXIT
stage=formal
phase formal
"$NATIVE_ENV/bin/python" -u train_fixed.py "$home/formal" >>"$home/logs/formal.log" 2>&1 &
pid=$!
echo "$pid" >"$home/train.pid"
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid"' TERM INT
wait "$pid"
if [[ -e "$home/formal/DONE" ]]; then phase completed; else phase paused; fi
