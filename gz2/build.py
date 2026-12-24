"""Overlay the unchanged local GZ1 model stack, never edit a running mount."""
import sys,json,hashlib,shutil
from pathlib import Path
src,d=map(Path,sys.argv[1:])
here=Path(__file__).resolve().parent
for n,h in json.loads((src/'sha.json').read_text()).items():
    assert hashlib.sha256((src/n).read_bytes()).hexdigest()==h,n
shutil.copytree(src,d)
for n in ('structure.py','gz_tasks.py'):shutil.copy(here/n,d)
def edit(n,old,new):
    p=d/(n+'.py');s=p.read_text()
    assert s.count(old)==1,(n,old)
    p.write_text(s.replace(old,new))
edit('gz_policy',"revision='GZ1'","revision='GZ2'")
edit('online',"    f.serve()\n    if m=='vd':","    if m!='gzero':f.serve()\n    if m=='vd':")
edit('online','    e=Engine()',"""    e=Engine()
    e.limit_eval=True""")
edit('online','        if st[\'dry\']>=16:',"""        if st['empty_rounds']>=8 or (st['step']>=8 and all(
                json.loads((OUT/'rounds'/('round-%06d.json'%k)).read_bytes())['detail']['pool_valid']<4
                for k in range(st['step'],st['step']-8,-1))):
            f.snapshot(st)
            raise RuntimeError('GZ2 collapsed proposal pool or preference supply')
        if st['dry']>=16:""")
edit('online',"        items=[]","""        proof=e.meter[-1]
        if proof['limit']!=24 or proof['preemptions']!=0 or proof['restored']!=proof['before'] or proof['groups']!=len(tasks):
            raise RuntimeError('invalid online24 scheduling')
        save(target/f'{step:06}-{sp}.online24.json',proof)
        items=[]""")
edit('online','            if accepted(OUT,st):',"""            if accepted(OUT,st):
                e.epoch='eval/'
                f.serve()
                e.gen('schedule-check',[e.chat('Give the integer two.')]*25,1,16,True)
                proof=e.meter[-1]
                assert proof['limit']==24 and proof['before']==proof['restored'] and proof['preemptions']==0
                save(OUT/'schedule.json',proof)""")
edit('runtime',"        outs=self.llm.generate([dict(prompt_token_ids=x) for x in inp],params,use_tqdm=False)", """        sched=self.llm.llm_engine.scheduler
        assert len(sched)==1
        sc=sched[0].scheduler_config
        n0=sc.max_num_seqs
        limit=24 if self.epoch=='eval/' else n0
        before=sched[0].num_cumulative_preemption
        try:
            sc.max_num_seqs=limit
            outs=self.llm.generate([dict(prompt_token_ids=x) for x in inp],params,use_tqdm=False)
        finally:
            sc.max_num_seqs=n0
        preempt=sched[0].num_cumulative_preemption-before""")
edit('runtime',"prompts[i].endswith('<question>')","tag.split('/')[-1] in ('generate','regenerate')")
edit('runtime','info=dict(tag=tag,model=',"""info=dict(tag=tag,preemptions=preempt,before=n0,limit=limit,restored=sc.max_num_seqs,
                  truncated=sum(x['stop']=='length' for r in rows for x in r),model=""")
edit('runtime',"else ['</answer>'] if prompts[i].endswith('<answer>\\n(1)') else None","else ['</answer>'] if tag.split('/')[-1] in ('generate-hard','regenerate-hard','solver') else None")
(d/'sha.json').write_text(json.dumps({str(p.relative_to(d)):hashlib.sha256(p.read_bytes()).hexdigest() for p in d.rglob('*.py')}))
