#!/bin/bash
# Called inside a checksum-verified work directory. Every replica takes the same output lock.
set -euo pipefail
unset PYTHONOPTIMIZE
size=$1; method=$2; first=$3; second=$4; dep=$5
[[ $method == azr || $method == gzero ]]
[[ $size == 4 || $size == 8 ]]
archive="$base/releases/$dep.tgz"
echo "$dep  $archive" | sha256sum -c -
tar -xzf "$archive" wheels heldout.py kk_score.py knights.json crux.json erdos.json omega6.json
export PYTHONPATH="$PWD/lib:$PWD" GB_LORA=1 VLLM_USE_V1=0 Q23_COMPAT=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=2
export GB_Q23="$size" GB_MODEL="/tmp/q23-${size}b" PYTHONDONTWRITEBYTECODE=1
python - <<'PY'
import glob,zipfile,hashlib,json,pathlib
for f,h in json.load(open('sha.json')).items():assert hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()==h
for p in glob.glob('wheels/*.whl'):zipfile.ZipFile(p).extractall('lib')
PY
mkdir -p "$GB_MODEL"
(
 flock -w 1200 8
 cd "$GB_MODEL"
 list="$base/releases/q23-$size.sha"
 if [[ ! -f .ready ]];then
  test -s "$list"
  while read -r hash file;do cat "$base/releases/q23-$size-$file-"* >"$file";done <"$list"
  sha256sum -c "$list" --quiet
  touch .ready
 elif [[ -s "$list" ]];then sha256sum -c "$list" --quiet
 else [[ $method == azr && -s config.json ]];fi
) 8>"$GB_MODEL/lock"
lane(){
 local b=$2 out trial tmp rc mem
 export CUDA_VISIBLE_DEVICES=$1
 [[ $b =~ ^(knights|omega6|crux|erdos)$ ]]
 if [[ $method == gzero ]];then
  out="$runs/q23gz3-${size}b-gzero-$b"
 else
  out="$runs/q23p1-${size}b-azr-$b"
 fi
 mkdir -p "$out"
 exec 9>"$out/worker.lock"
 flock -n -E 73 9 || { rc=$?; [[ $rc == 73 ]] && return 0;exit "$rc"; }
 if [[ -s "$out/DONE" ]];then return 0;fi
 printf '%s %s\n' "$HOSTNAME" "$1" >"$out/worker.txt"
 mem=$(nvidia-smi -i "$1" --query-gpu=memory.total --format=csv,noheader,nounits)
 export MAX_SEQ=24 KV_BLOCKS=1300 TRAIN_TOKENS=2048
 if [[ $size == 4 ]];then export KV_BLOCKS=3150 TRAIN_TOKENS=4096;fi
 if ((mem>60000));then export MAX_SEQ=32 KV_BLOCKS=3950 TRAIN_TOKENS=6144;fi
 tmp=$(mktemp -d "$PWD/phase.XXXXXXXX")
 if [[ $method == gzero && ( $b == knights || $b == omega6 ) ]];then python test_ko.py;fi
 trial=$(mktemp -d "$out/pilot.XXXXXXXX")
 export GB_OUT=$trial GZ_LOCAL="$tmp/test"
 echo "pilot $trial" >"$out/stage"
 python -u online.py "$method" "$b" --smoke >>"$trial/run.log" 2>&1
 grep -q RELOAD_REQUIRED "$trial/run.log"
 python -u online.py "$method" "$b" --smoke >>"$trial/run.log" 2>&1
 for f in PASS health.json schedule.json;do test -s "$trial/$f";done
 python verify.py "$trial" "$tmp/proof"
 cp "$trial/PASS" "$out/pilot.ok"
 export GB_OUT=$out GZ_LOCAL="$tmp/train"
 echo "formal $trial" >"$out/stage"
 while true;do
  rc=0
  python -u online.py "$method" "$b" >>"$out/run.log" 2>&1 || rc=$?
  [[ $rc == 75 ]] || break
 done
 [[ $rc == 0 && -s "$out/DONE" ]]
 python verify.py "$out" "$tmp/final"
 echo complete >"$out/stage"
}
if [[ $second == - ]];then lane 0 "$first";else
 lane 0 "$first" & p=$!
 lane 1 "$second" & q=$!
 rc=0;wait "$p" || rc=1;wait "$q" || rc=1;exit "$rc"
fi
