#!/bin/bash
set -euo pipefail
umask 077
[[ $# == 4 && $1 =~ ^[0-9]+$ && $2 =~ ^Octo(Agent0|GRPO|VD|CP)$ && $3 =~ ^(crux|knights|erdos|omega6)$ && $4 == /* ]]
cd "$(dirname "$0")"
export RSI_NODE_CACHE="${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}"
export OCTO_ARM="$2" INA_BENCH="$3" GB_MODEL="$RSI_NODE_CACHE/models/OctoThinker-3B-Hybrid-Base"
export OCTO_SHA="$(sha256sum octo30.sh train_fixed.py octobase/*.py | sha256sum|cut -c1-64)"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE Q23_COMPAT RANK WORLD_SIZE LOCAL_RANK
export PATH="$NATIVE_ENV/bin:$PATH" VLLM_USE_V1=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=17 TOKENIZERS_PARALLELISM=false INA_NATIVE=1 INA_F_SIZE=4 INA_ARM=GRPO RSI_MAX_LORAS=3 RSI_TOKEN_ONLY=1 RSI_REUSE_BATCH=1
export GB_Q23=4 GB_LORA=1 TRAIN_TOKENS=4096 MAX_SEQ=48 VD_VOTES=8 VD_EARLY=1 VD_PAIRED=0
unset KV_BLOCKS INA_ERDOS_40G INA_24GB
py="$NATIVE_ENV/bin/python"
[[ -x "$py" && -s "$GB_MODEL/config.json" ]]
if [[ ${O30_CHECK:-0} == 1 ]];then
 export CUDA_VISIBLE_DEVICES=""
 if [[ $2 == OctoGRPO ]];then
  "$py" -c 'import os,train_fixed as t; t.build(os.environ["INA_BENCH"],t.Path(os.environ["GRPO_DATA"]));print("GRPO_CPU_PASS")'
 else
  "$py" octobase/train30.py --check
 fi
 exit
fi
mkdir -p "$4/formal" "$4/logs"
exec 9>"$4/active.lock";flock -n 9
exec 8>"/tmp/field-q3-$UID-$1.lock";flock -n 8
test ! -e "$4/formal/DONE" && test ! -e "$4/HOLD" || exit 75
export GB_OUT="$4/formal" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${INA_DEVICE:-$1}"
export INA_EXPECTED_UUID="$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)"
[[ $INA_EXPECTED_UUID == GPU-* && -z $(nvidia-smi -i "$INA_EXPECTED_UUID" --query-compute-apps=pid --format=csv,noheader) ]]
export TMPDIR="$RSI_NODE_CACHE/tmp" OCTO_CK="$RSI_NODE_CACHE/o30-ckpt/$(echo "$4"|sha256sum|cut -c1-20)/session-$$"
mkdir -p "$TMPDIR" "$OCTO_CK"
echo "$$" >"$4/train.pid"
if [[ $2 == OctoGRPO ]];then exec "$py" -u train_fixed.py "$GB_OUT";fi
exec "$py" -u octobase/train30.py
