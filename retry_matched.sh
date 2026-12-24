#!/usr/bin/env bash
# GPU BENCH WORK_ROOT ARM SCHEME PINNED_CODE ORIGINAL_FORMAL
# Runs only after the original guard exited with a late-vs-cold speed mismatch.
set -euo pipefail
umask 077
[[ $# == 7 ]]
gpu=$1 bench=$2 home=$(realpath "$3") arm=$4 scheme=$5 code=$(realpath "$6") old=$(realpath "$7")
[[ $gpu =~ ^[0-7]$ && ( $arm == uniform || $arm == feedback ) ]]
[[ $scheme == window || $scheme == independent ]]
[[ $bench == erdos || $bench == omega6 ]]
here=$(realpath "$(dirname "$0")")
cd "$code"
unset PYTHONOPTIMIZE PYTHONHOME INA_OMEGA_VERSION INA_GRPO_PATH INA_GRPO_SHA256 INA_TRIP_SOURCE
export INA_FAMILY="$arm"
export RSI_NODE_CACHE="${RSI_NODE_CACHE:-/tmp/gch-rsi-cache-$UID}"
export PATH="$RSI_NODE_CACHE/azr/bin:$PATH" PYTHONPATH="$RSI_NODE_CACHE/overlay" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec 7>"$home/family.lock"
flock -n 7
d="$home/runs/$bench/$scheme"; mkdir -p "$home/logs"
test ! -e "$d/formal/config.json"
phase(){ printf '%s\n' "$1" >"$home/.phase.tmp"; mv "$home/.phase.tmp" "$home/phase"; }
test "$(cat "$home/phase")" = failed_validation
grep -q '^AssertionError: .*below 80% of reference' "$home/logs/check.log"
test ! -e "$home/logs/check-matched.log"
test ! -e "$d/formal/DONE"
read -r card uuid < "$d/trial/gpu"
[[ $card == "$gpu" && $uuid == GPU-* && $uuid == "$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)" ]]
stage=reference
trap 'rc=$?; if ((rc)); then phase "failed_$stage";fi' EXIT
ref=$(python "$here/matched_reference.py" "$old" "$d/trial" "$bench" "$scheme")
printf '%s %s\n' "$old" "$ref" > "$home/logs/reference-matched.txt"
export INA_REFERENCE_QPH="$ref"
stage=validation;phase "$stage"
python scale_check.py "$d/trial" "$bench" "$scheme" >"$home/logs/check-matched.log" 2>&1
cat "$home/logs/check-matched.log"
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
