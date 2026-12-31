"""Read-only. Run with the absolute path to the four run directories' parent."""
from pathlib import Path
import datetime, sys, json, time, statistics
for d in sorted(Path(sys.argv[1]).iterdir()):
    if not d.is_dir():continue
    names=sorted((d/'rounds').glob('round-*.json'))[-80:]
    z=[json.loads(p.read_text()) for p in names]
    print(d.name,'done' if (d/'DONE').exists() else 'open',flush=True)
    if z:
        elapsed=names[-1].stat().st_mtime-names[0].stat().st_mtime
        q=z[-1]['questions']
        qph=3600*(q-z[0]['questions'])/elapsed if elapsed>0 else 0
        print('round',z[-1]['round'],'questions',q,'age_sec',int(time.time()-names[-1].stat().st_mtime),'groups/h',round(qph),'ETA_h',round((60000-q)/qph,2) if qph else '-')
        print('last grad',z[-1]['grad_norm'],'positive rounds',sum(r['grad_norm']>0 for r in z),'/',len(z),'G8',all(r['solver_samples']==r['unique']*8 for r in z),'family',z[-1].get('family_questions'))
        print('mean_s', {k:round(statistics.mean(max(t.get(k,0) for t in r['timing']) for r in z),3) for k in z[-1]['timing'][0]})
    if (d/'evals.jsonl').exists():
        scores={}
        for line in (d/'evals.jsonl').read_text().splitlines():
            try: r=json.loads(line)
            except ValueError: continue
            if r['split'] in ('test','test_in','test_out'):scores[r['split']]=(r['questions'],r['correct'],r['total'])
        print('eval',scores)
    if (d/'ckpt/LATEST').exists():print('ckpt',(d/'ckpt/LATEST').read_text().strip())
