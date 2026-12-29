#!/usr/bin/env bash
# GPU (nvidia-smi index) BENCH RUN_ROOT ARM. For noncontiguous CUDA ordinals set INA_DEVICE.
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^[0-9]+$ && $3 == /* && $4 =~ ^(V[1-7]|E[1-6]|O[1-7]|H[0-5]|H0F|F2|F2ND|F3|F4|F4ND)$ ]]
[[ $2 == knights && $3 == *[kK]2* ]]
gpu=$1 bench=$2 arm=$4
[[ $arm == F4 && ${INA_F_SIZE:-4} == 4 ]]
export INA_F_SIZE=4
case "$bench" in crux|omega6) ;; knights|erdos) [[ $arm != V7 ]];; *) exit 2;; esac
cd "$(dirname "$0")"
mkdir -p "$3/logs"
home=$(realpath "$3")
export RSI_NODE_CACHE="${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}"
size=4
if [[ $arm == F2* || $arm == F3 || $arm == F4* ]]; then
    size=${INA_F_SIZE:?Specify 4 or 8}
    [[ $size == 4 || $size == 8 ]]
    [[ $arm != F4ND || ( $size == 4 && $bench == crux ) ]]
    [[ $arm != F3 || $size == 4 ]]
    [[ $arm != F2ND || ( $size == 4 && ( $bench == knights || $bench == crux ) ) ]]
    [[ ${INA_TRIAL_ONLY:-0} == 0 && -z ${INA_H_WARM:-} && -z ${INA_H_FORK_ROUND:-} ]]
fi
if [[ $arm == O* ]]; then
    [[ $bench == omega6 ]]
    case "$arm" in O1|O2|O5) size=8;; esac
fi
trial_end=3
if [[ $arm == H0F ]]; then [[ $bench == erdos ]]; fi
if [[ $bench == erdos && $arm == H* ]]; then
    [[ $arm =~ ^(H0F|H0|H1|H5)$ && -z ${INA_H_WARM:-} && -z ${INA_H_FORK_ROUND:-} ]]
    trial_end=10
    export INA_ERDOS_40G=1
    export TMPDIR="$RSI_NODE_CACHE/tmp"
    mkdir -p "$TMPDIR"
else
    unset INA_ERDOS_40G
fi
export INA_MODEL="$RSI_NODE_CACHE/models/OctoThinker-3B-Hybrid-Base"
[[ -s "$INA_MODEL/model.safetensors.index.json" && -x "$NATIVE_ENV/bin/python" ]]
[[ $(realpath "$NATIVE_ENV") == "$RSI_NODE_CACHE/"* ]]
exec 9>"$home/active.lock"
flock -n 9
exec 8>"/tmp/field-q3-$UID-$gpu.lock"
flock -n 8
test ! -e "$home/formal/DONE"
test ! -e "$home/HOLD"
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
if [[ $arm == F2* || $arm == F3 || $arm == F4* || ( $bench == erdos && $arm == H* && ${INA_TRIAL_ONLY:-0} == 0 ) ]]; then
    # Keep every training group. Never silently initialize over a legacy prefix.
    if [[ -e $home/trial/ckpt/LATEST ]]; then
        echo 'Use the original release and the verified prefix bridge for existing runs.' >&2
        exit 2
    fi
elif [[ $arm == O* && ${INA_TRIAL_ONLY:-0} == 0 ]]; then
    test -s "${INA_O_TRIAL_DIR:-$home/trial}/PASS.json"
else
    if [[ ! -f "$home/trial/PASS.json" ]]; then
        test ! -e "$home/formal/config.json"
        if [[ ! -e "$home/trial/ckpt/LATEST" ]] || grep -qx round-000000.pt "$home/trial/ckpt/LATEST"; then
            run trial 1
            grep -qx round-000001.pt "$home/trial/ckpt/LATEST"
        fi
        run trial "$trial_end"
    fi
    stage=validation
    phase "$stage"
    python native_check.py "$home/trial" "$bench" "$arm" 2>&1 | tee -a "$home/logs/check.log"
    if [[ $(printenv INA_TRIAL_ONLY || true) == 1 ]]; then phase passed; exit 0; fi
fi
"$NATIVE_ENV/bin/python" octo_base.py "$INA_MODEL" "$RSI_NODE_CACHE" "$bench" >"$home/logs/inputs.log" 2>&1
test ! -e "$home/HOLD"
run formal 0
if [[ ! -e "$home/formal/DONE" ]]; then phase paused; exit 0; fi
python native_check.py "$home/formal" "$bench" "$arm"
phase completed
