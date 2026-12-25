#!/usr/bin/env bash
# GPU (nvidia-smi index) BENCH RUN_ROOT ARM. For noncontiguous CUDA ordinals set INA_DEVICE.
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^[0-9]+$ && $3 == /* && $4 =~ ^(V[1-7]|E[1-6]|O[1-7])$ ]]
gpu=$1 bench=$2 arm=$4
case "$bench" in crux|omega6) ;; knights|erdos) [[ $arm != V7 ]];; *) exit 2;; esac
cd "$(dirname "$0")"
mkdir -p "$3/logs"
home=$(realpath "$3")
export RSI_NODE_CACHE="${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}"
size=4
if [[ $arm == O* ]]; then
    [[ $bench == omega6 ]]
    case "$arm" in O1|O2|O5) size=8;; esac
fi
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
run(){
    stage=$1-$2
    phase "$stage"
    "$NATIVE_ENV/bin/python" -u native_run.py "$1" "$2" "$home/$1" >>"$home/logs/$stage.log" 2>&1 &
    pid=$!
    echo "$pid" >"$home/train.pid"
    wait "$pid"
}
if [[ $arm == O* ]]; then
    [[ ${INA_TRIAL_ONLY:-0} == 0 ]]
    printf '%s\n' 'formal only, no trial' >"$home/run_mode"
else
    if [[ ! -f "$home/trial/PASS.json" ]]; then
        test ! -e "$home/formal/config.json"
        if [[ ! -e "$home/trial/ckpt/LATEST" ]] || grep -qx round-000000.pt "$home/trial/ckpt/LATEST"; then
            run trial 1
            grep -qx round-000001.pt "$home/trial/ckpt/LATEST"
        fi
        run trial 3
    fi
    stage=validation
    phase "$stage"
    python native_check.py "$home/trial" "$bench" "$arm" 2>&1 | tee -a "$home/logs/check.log"
    if [[ $(printenv INA_TRIAL_ONLY || true) == 1 ]]; then phase passed; exit 0; fi
fi
run formal 0
if [[ ! -e "$home/formal/DONE" ]]; then phase paused; exit 0; fi
python native_check.py "$home/formal" "$bench" "$arm"
phase completed
