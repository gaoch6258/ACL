#!/usr/bin/env bash
# GPU erdos|omega6 WORK_ROOT uniform|feedback REFERENCE_QPH
set -euo pipefail
umask 077
[[ $# == 5 || $# == 6 ]]
scheme=${6:-window}
[[ $scheme == window || $scheme == independent ]]
gpu=$1 bench=$2 home=$(realpath "$3") arm=$4 ref=$5
[[ $gpu =~ ^[0-7]$ && ( $arm == uniform || $arm == feedback ) ]]
case "$bench" in erdos) cycle=9;; omega6) cycle=6;; *) exit 2;; esac
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE PYTHONHOME INA_OMEGA_VERSION INA_GRPO_PATH INA_GRPO_SHA256 INA_TRIP_SOURCE
export INA_FAMILY="$arm" INA_REFERENCE_QPH="$ref"
export RSI_NODE_CACHE="${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}"
export PATH="$RSI_NODE_CACHE/azr/bin:$PATH" PYTHONPATH="$RSI_NODE_CACHE/overlay" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 7>"$home/family.lock"
flock -n 7
d="$home/runs/$bench/$scheme"; mkdir -p "$home/logs"
test ! -e "$d/formal/config.json"
test ! -e "$d/trial/config.json"
phase(){ printf '%s\n' "$1" >"$home/.phase.tmp"; mv "$home/.phase.tmp" "$home/phase"; }
stage=preflight
trap 'rc=$?; if ((rc)); then phase "failed_$stage";fi' EXIT
python - "$home" "$bench" "$ref" "$scheme" <<'PY'
import math,sys
from pathlib import Path
size=Path(sys.argv[1],"model").resolve(strict=True).name
ref=float(sys.argv[3])
expected={("Qwen3-8B-Base","erdos"):1959.29,("Qwen3-8B-Base","omega6"):450.24,
          ("Qwen3-4B-Base","erdos"):999.71,("Qwen3-4B-Base","omega6"):582.37}
if sys.argv[4]=="independent":
    expected={("Qwen3-8B-Base","erdos"):1443.58,("Qwen3-8B-Base","omega6"):547.90,
              ("Qwen3-4B-Base","erdos"):1214.41,("Qwen3-4B-Base","omega6"):702.57}
assert math.isfinite(ref) and abs(ref-expected[size,sys.argv[2]])<0.02
PY
for k in "$cycle" "$((cycle+1))";do
 stage=trial_$k;phase "$stage"
 bash scale.sh "$gpu" "$bench" "$home" trial "$scheme" "$k" >>"$home/logs/trial-$k.log" 2>&1
 test "$(cat "$d/trial/ckpt/LATEST")" = "$(printf 'round-%06d.pt' "$k")"
done
stage=validation;phase "$stage"
python scale_check.py "$d/trial" "$bench" "$scheme" >"$home/logs/check.log" 2>&1
cat "$home/logs/check.log"
phase passed
stage=formal;phase formal
bash scale.sh "$gpu" "$bench" "$home" formal "$scheme" >>"$home/logs/formal.log" 2>&1
test -s "$d/formal/DONE"
python - "$d/formal" "$scheme" <<'PY'
import sys,json
from pathlib import Path
from rsi.train.local_ckpt import latest,sha
d=Path(sys.argv[1]);ck=d/'ckpt';n=latest(ck)
end,budget=(500,30000) if sys.argv[2]=="independent" else (556,29997)
assert n==f'round-{end:06d}.pt'  and sha(ck/n)==(ck/(n+'.sha256')).read_text()
assert json.loads((d/'DONE').read_text())['questions']==budget
z=json.loads((d/'evals.jsonl').read_text().splitlines()[-1])
assert z['questions']==budget and z['eval_max_seqs']==24 and z['eval_preemptions']==0
PY
phase done
