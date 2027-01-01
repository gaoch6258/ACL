#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
gpu=$1 size=$2 arm=$3 home=$4
[[ $gpu =~ ^[0-7]$ && $size =~ ^[38]b$ && $home == /* && $home == *ka01* ]]
: "${RSI_NODE_CACHE:?}" "${NATIVE_ENV:?}" "${OCTO_PANELS:?}" "${OCTO_SHA:?}"
export PATH="$NATIVE_ENV/bin:$PATH" GB_MODEL="$RSI_NODE_CACHE/models/OctoThinker-${size%b}B-Hybrid-Base"
export GB_LORA=1 GB_Q23=4 SOC_PPO=1 OCTO_ARM="$arm" INA_BENCH=knights VD_VOTES=8 VD_EARLY=1 VD_PAIRED=0 VLLM_USE_V1=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=17 TOKENIZERS_PARALLELISM=false
export MAX_SEQ=48 KV_BLOCKS=9216 TRAIN_TOKENS=3072 GB_OUT="$home/formal" PYTHONPATH="$PWD"
export OCTO_CK="$RSI_NODE_CACHE/ckpt/ka01-$size-$arm" TMPDIR="$RSI_NODE_CACHE/tmp/ka01-$size-$arm"
mkdir -p "$home" "$TMPDIR" "$OCTO_CK"
case "$arm" in
 AZR) cd ka-base/azr; cmd=(online.py azr knights);;
 SoC) cd ka-base/soc; cmd=(online.py gate knights);;
 OctoVD|OctoCP|OctoAgent0) cd ka-base/octobase; cmd=(train30.py);;
 *) exit 2;;
esac
test -s "$GB_MODEL/config.json" && test -x "$NATIVE_ENV/bin/python" && test -s "$OCTO_PANELS/knights.json"
if [[ ${5:-} == check ]];then
 export CUDA_VISIBLE_DEVICES=''
 if [[ $arm == Octo* ]]; then python train30.py --check;else python -c 'import online,heldout,ka01;assert len(heldout.Panel("knights").holdout("test"))==500';fi
 exit
fi
exec 9>"$home/active.lock"; flock -n 9
exec 8>"/tmp/field-q3-$UID-$gpu.lock"; flock -n 8
test ! -e "$GB_OUT/DONE" && test ! -e "$home/HOLD"
test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)"
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID INA_EXPECTED_UUID="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"
mkdir -p "$GB_OUT"
echo $$ >"$home/train.pid"
exec python -u "${cmd[@]}"
