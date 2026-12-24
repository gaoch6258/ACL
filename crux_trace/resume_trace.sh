#!/bin/bash
set -euo pipefail
out="$runs/q23p0-8b-azr-crux"
audit="$runs/trace-repair-8b-crux"
release=76f68137e996d4ffd4fa00b893c5a9cbbb7f8f5d4d9668a5fb8a9e6a096479f7
sealed=2c7e6bbd020d6326072e0cfa43a3fc167119f8a48d2cff9db66e3273b83fe335
for hash in "$release" "$sealed";do echo "$hash  $base/releases/$hash.tgz"|sha256sum -c -;done
tar -xzf "$base/releases/$release.tgz"
tar -xzf "$base/releases/$sealed.tgz" wheels heldout.py kk_score.py knights.json crux.json erdos.json omega6.json
export PYTHONPATH="$PWD/lib:$PWD" GB_LORA=1 VLLM_USE_V1=0 Q23_COMPAT=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=2
python - <<'PY'
import glob,zipfile
for p in glob.glob('wheels/*.whl'):zipfile.ZipFile(p).extractall('lib')
PY
export GB_Q23=8 GB_MODEL=/tmp/q23-8b CUDA_VISIBLE_DEVICES=0
export MAX_SEQ=24 KV_BLOCKS=1300 TRAIN_TOKENS=2048 GB_OUT="$out"
test -s "$out/config.json" && test -e "$GB_MODEL/.ready"
if [[ ${1:-} == check ]]; then
 CUDA_VISIBLE_DEVICES='' python test_trace.py
 CUDA_VISIBLE_DEVICES='' python - <<'PY'
import json
from runtime import OUT
from trace_repair import training_tasks,variant
from domains import forward
tasks=training_tasks(OUT,500)
assert all(variant(forward('crux',t['x']),'short') for t in tasks)
assert not json.loads((OUT/'config.json').read_bytes())['smoke']
print('CHECKED',len(tasks))
PY
 exit 0
fi
exec 9>"$out/launch.lock"
flock -n 9 || exit 78
mkdir -p "$audit"
exec >>"$audit/operations.log" 2>&1
date -Is
python verify.py "$out" "$audit/pre" |tee "$audit/pre-proof"
grep -q '^VERIFIED' "$audit/pre-proof"
arm=original
if [[ ! -s "$audit/decision.json" ]];then
 if timeout 540 python -u trace_repair.py probe "$audit/pilot.json";then
    arm=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["choice"])' "$audit/pilot.json")
 fi
 if [[ "$arm" == short || "$arm" == state ]];then
    trial=$(mktemp -d "$audit/trial.XXXXXX")/isolated
    mkdir -p "$trial"
    cp -r "$out/ckpt" "$trial/"
    if ! GB_OUT="$trial" timeout 540 python -u trace_repair.py trial "$arm" || [[ ! -s "$trial/PASS" ]];then
       echo TRIAL_DECLINED
       arm=original
    fi
 fi
 python - "$out" "$audit" "$arm" <<'PY'
import sys,json,pathlib,os,time
out,audit=map(pathlib.Path,sys.argv[1:3])
r=json.loads((out/'ckpt/latest.json').read_text())
meta=json.loads((out/'ckpt'/r/'meta.json').read_text())
assert (audit/'pre'/r/'verified.json').exists()
decision=dict(training_prompt=sys.argv[3],after_round=meta['config']['step'],after_questions=meta['config']['q'],time=time.time(),test_prompt='unchanged')
(audit/'decision.tmp').write_text(json.dumps(decision))
os.replace(audit/'decision.tmp',audit/'decision.json')
print('DECISION',decision)
PY
fi
arm=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["training_prompt"])' "$audit/decision.json")
cmd=(online.py azr crux)
if [[ "$arm" == short || "$arm" == state ]];then cmd=(trace_repair.py train "$arm"); fi
echo "CRUX TRAIN PROMPT $arm" >>"$out/run.log"
while true;do
 rc=0
 python -u "${cmd[@]}" >>"$out/run.log" 2>&1 || rc=$?
 if [[ "$rc" == 75 ]];then continue; fi
 if [[ "$rc" != 0 && "${cmd[0]}" == trace_repair.py ]];then
    echo "Trace run failed $rc, restoring original training command"
    cmd=(online.py azr crux)
    date -Is >"$audit/REVERTED"
    continue
 fi
 break
done
[[ $rc == 0 && -s "$out/DONE" ]]
