"""Extend an isolated P1 Knights or GZ3 Erdős build. Never mutate an input release."""
import hashlib,json,shutil,sys,subprocess
from pathlib import Path
source,d=map(Path,sys.argv[1:3])
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in json.loads((source/'sha.json').read_bytes()).items():assert digest(source/n)==h,n
shutil.copytree(source,d,ignore=shutil.ignore_patterns('__pycache__'))
def edit(f,old,new):
    p=d/(f+'.py')
    s=p.read_text()
    assert s.count(old)==1,(f,old)
    p.write_text(s.replace(old,new))
if not (d/'gz_tasks.py').exists():
    f='knight_azr'
    edit(f,"    gs = e.gen('az-solve',ps,8,CAP[b]) if ps else []","""    from azr_domains_v2 import learnability
    fresh_ids=[i for i,x in enumerate(todo) if x[0] is not None]
    estimates=e.gen('az-estimate',[ps[i] for i in fresh_ids],8,CAP[b]) if fresh_ids else []
    assert len(estimates)==len(fresh_ids)
    by_index=dict(zip(fresh_ids,estimates))
    gs = e.gen('az-solve',ps,1,CAP[b]) if ps else []""")
    edit(f,'for (j,k,t),p,g in zip(todo,ps,gs):','for i,((j,k,t),p,g) in enumerate(zip(todo,ps,gs)):')
    edit(f,"h = rs.count(1.)","h = sum(reward(k,t,a)==1 for a in by_index.get(i,()))")
    edit(f,'scores[j] = 1-h/8 if h else 0.','scores[j] = learnability(h)')
    edit(f,'kind=k,h=h,t=t,replayed','kind=k,h=h,t=t,train_hit=int(rs[0]==1),estimated=j is not None,replayed')
    edit('gate_p1','if not any(grad[','if not all(grad[')
else:
    ko=Path(sys.argv[3])
    subprocess.run(['sha256sum','--quiet','-c','files.sha'],cwd=ko,check=True)
    for n in ('tasks_ko.py','test_ko.py'):
        shutil.copy(ko/n,d/n)
    s=(ko/'gz_tasks.py').read_text().split('def gzero(')[0]
    (d/'ko_tasks.py').write_text(s)
    edit('ko_tasks','    share=cluster_share(qs)','    from phased import shares\n    share=shares(qs)')
    edit('ko_tasks',"    g=e.gen(tag,[p],n,768)[0]","    g=[x for batch in e.gen(tag,[p]*(n//16),16,768) for x in batch]")
    edit('online',"assert m=='gzero' and b in ('crux','erdos')","assert m=='gzero' and b in ('crux','erdos','knights','omega6')")
    edit('online',"interval=1000 if LORA and b=='omega6' else 1024","interval=1024")
    edit('phased',"""    from gz_tasks import sample,rewards,audit
    smoke='--smoke' in sys.argv
    assert b in ('crux','erdos')""","""    if b in ('knights','omega6'):
        from ko_tasks import sample,rewards,audit
        from tasks_ko import answer as parse_answer
    else:
        from gz_tasks import sample,rewards,audit
        def parse_answer(b,a,x):
            return answer(b, a)
    smoke='--smoke' in sys.argv
    assert b in ('crux','erdos','knights','omega6')""")
    for var in ('a','c'):
        edit('phased','answer(b,'+var+')','parse_answer(b,'+var+',meta[i][0])')
    edit('runtime',"('generate-hard','regenerate-hard','solver') else None","('generate-hard','regenerate-hard','solver') or (self.epoch=='eval/' and prompts[i].endswith('<answer>\\n(1)')) else None")
    edit('phased',"z['loops']==0","s['scored']>0 and z['loops']==0")
    if 'async' in sys.argv[4:]:
        for n in ('archive_ko.py','lora_online.py'):
            shutil.copy(ko/n,d/n)
        edit('online',"    ck=OUT/'ckpt'","    import archive_ko\n    archive_ko.drain()\n    ck=OUT/'ckpt'")
        edit('online','        if stop:return\n        if not smoke','        if stop:\n            import archive_ko\n            archive_ko.drain()\n            return\n        if not smoke')
        edit('online','            sys.exit(75)','            import archive_ko\n            archive_ko.drain()\n            sys.exit(75)')
for p in d.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')
(d/'sha.json').write_text(json.dumps({str(p.relative_to(d)):digest(p) for p in d.rglob('*.py')},sort_keys=True))
