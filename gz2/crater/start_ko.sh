#!/bin/bash
set -euo pipefail
cd ko
export PYTHONPATH="$PWD:$(dirname "$PWD")/lib"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE GZ_CHECK
b=$1
[[ "$b" == knights || "$b" == omega6 ]]
[[ "$GB_Q23" == 4 || "$GB_Q23" == 8 ]]
out=$GB_OUT
[[ $out == "$runs/q23-$GB_Q23"b-gzero-"$b" ]]
jobtmp=$(mktemp -d /tmp/gzko.XXXXXXXX)
export GZ_LOCAL="$jobtmp/pilot"
trap 'rm -rf -- "$jobtmp"' EXIT
phase(){
  printf '%s %s %s %s\n' "$(date -u +%FT%TZ)" "$1" "$HOSTNAME" "$CUDA_VISIBLE_DEVICES" >"$out/phase.tmp"
  mv "$out/phase.tmp" "$out/gz2.phase"
}
trap 'rc=$?; phase "blocked-$rc"; exit "$rc"' ERR
phase preflight
sha256sum -c files.sha >/dev/null
(cd "$GB_MODEL"; sha256sum -c "$base/releases/q23-$GB_Q23.sha" >/dev/null)
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=name,uuid,memory.total --format=csv,noheader >"$out/gz2.gpu"
grep -qi A100 "$out/gz2.gpu"
# Keep trial and formal GPU settings identical. No global scheduler changes.
if ((KV_BLOCKS==1300));then export MAX_SEQ=24;elif ((KV_BLOCKS==3950));then export MAX_SEQ=64;else export MAX_SEQ=96;fi
python test_ko.py
trial=$(mktemp -d "$out/pilot.XXXXXXXX")
export GB_OUT=$trial
phase smoke
for i in 1 2;do
 GZ_CHECK=1 python -u online.py gzero "$b" --smoke >>"$trial/run.log" 2>&1
done
python verify.py "$trial" "$GZ_LOCAL/verified"
python gate_ko.py "$trial" "$b" "$GB_Q23" >"$trial/report.tmp"
mv "$trial/report.tmp" "$trial/QUALIFIED"
cp "$trial/QUALIFIED" "$out/qualified.tmp"
mv "$out/qualified.tmp" "$out/gz2.qualified.json"
cat "$trial/QUALIFIED"
export GB_OUT=$out GZ_LOCAL="$jobtmp/formal"
phase formal
while :;do
 rc=0
 python -u online.py gzero "$b" >>"$GB_OUT/run.log" 2>&1 || rc=$?
 if ((rc==75));then continue;fi
 if ((rc!=0));then phase "blocked-$rc";exit "$rc";fi
 break
done
test -s "$out/DONE"
python verify.py "$out" "$GZ_LOCAL/verified"
phase complete
