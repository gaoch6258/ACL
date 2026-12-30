"""Inline 30,000 independent solver-query groups, with separate held-out panels."""
import json,math,os,sys,signal,time,hashlib
from pathlib import Path
from importlib.metadata import version
import torch
from runtime import Engine,OUT,CAP,save
from panel30 import evaluation,used
from archive import drain,sha
from heldout import Panel
arm=os.environ['OCTO_ARM']
bench=os.environ['INA_BENCH']
if arm=='OctoAgent0':
    import agent
    from ppo import Online,OPTIONS
elif arm in ('OctoVD','OctoCP'):
    from lora_online import Online,OPTIONS
    import vd, arms
else:raise ValueError(arm)
BUDGET=30000
gate=(1,3,10)
stop=[]
def check():
    assert __debug__ and os.environ['VLLM_USE_V1']=='0'
    for k,v in {'torch':'2.6.0','vllm':'0.8.5.post1','transformers':'4.51.1','peft':'0.14.0'}.items():
        assert version(k).split('+')[0]==v
    from vllm.model_executor.models.llama import LlamaForCausalLM
    from transformers import AutoTokenizer
    from runtime import MODEL,fmt
    from contracts import knight_input
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    assert (tok.bos_token_id,tok.eos_token_id,len(tok))==(128000,128001,128256)
    panel=Panel(bench)
    counts=dict(crux=800,knights=500,erdos=296)
    for split,total in ({'test_in':600,'test_out':300} if bench=='omega6' else {'test':counts[bench]}).items():
        tasks=panel.holdout(split)
        assert len(tasks)==total
        for t in tasks:
            p=panel.solver_prompt(t)
            if bench=='knights':p=knight_input(p)
            if not isinstance(p,str):
                assert len(p)==1
                p='Question: '+p[0]['content']+'\nAnswer:\n'
            ids=tok.encode(fmt(p),add_special_tokens=False)
            assert ids[0]==128000 and ids.count(128000)==1 and len(ids)+CAP[bench]<=6144
    print('O30_CPU_PASS',arm,bench,flush=True)
def round30(e,f,st):
    left=BUDGET-st['solver_queries']
    e.left=left
    f.serve()
    if arm=='OctoAgent0':
        d=agent.run(e,f,bench,24,False,left)
        delta=used(dict(detail=d,cost=e.meter,teacher_votes=5))
        stats=d['solver']
    else:
        fn=vd.vd if arm=='OctoVD' else arms.cp
        rows,d=fn(e,f,bench,st,min(left,32))
        stats=d['solver_update'] if 'solver_update' in d else f.train('solver',rows)
        tags=('solver','probe-labels','cp-check','vd-vote-generate','vd-vote-regenerate')
        delta=sum(x['groups'] for x in e.meter if x['tag'].split('/')[-1] in tags)
        assert delta==left-e.left+(len(d['results']) if arm=='OctoVD' else 0)
    assert 0<=len(d['results'])<=delta<=left
    return d,delta,stats
def main():
    cfg=dict(OPTIONS,method=arm,bench=bench,seed=17,questions=BUDGET,G=8,cap=CAP[bench],eval_seqs=24,eval_interval=1024,budget_unit='solver_queries',
        release=os.environ['OCTO_SHA'],panel_sha=sha(Path(os.environ['OCTO_PANELS'])/(bench+'.json')))
    if arm=='OctoVD':cfg.update(votes=vd.VOTES,retention=vd.ALPHA['4'],early=vd.EARLY)
    if arm=='OctoAgent0':cfg.update(teacher_votes=5,schedule='fast26')
    config=OUT/'config.json'
    if config.exists():assert json.loads(config.read_text())==cfg
    else:save(config,cfg)
    if (OUT/'DONE').exists():return
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *a:stop.append(True))
    e=Engine();e.epoch='start/'
    f=Online(e,True)
    root=OUT/'ckpt'
    if (root/'latest.json').exists():
        d=root/json.loads((root/'latest.json').read_text())
        for name,h in json.loads((d/'sha256.json').read_text()).items():assert sha(d/name)==h
    st=f.restore()
    if st is None:st=dict(q=0,step=0,solver_queries=0,empty=0,sec=0.,eval_due=True)
    def fingerprint():
        h=hashlib.sha256()
        for k,v in sorted(f.states['solver'][0].items()):
            h.update(k.encode());h.update(v.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    if not st['step']:st['initial_solver']=fingerprint()
    def evaluate():
        r=st['step'];u=st['solver_queries']
        stamp=OUT/f'panel-{r:06d}.ok'
        if stamp.exists():assert json.loads(stamp.read_text())==u;return
        p=OUT/'evals.jsonl'
        if p.exists():
            keep=[v for v in p.read_text().splitlines() if v.strip() and json.loads(v)['round']<r]
            tmp=p.with_suffix('.tmp');tmp.write_text(''.join(v+'\n' for v in keep));tmp.replace(p)
        f.serve()
        evaluation(e,bench,r,st['q'],u)
        assert all(x['preemptions']==0 and x['limit']==24 for x in e.meter if x['tag'].startswith('eval/'))
        save(stamp,u)
        if not r:save(OUT/'zero.json',dict(queries=0,preemptions=0))
    if st['eval_due']:evaluate()
    while st['solver_queries']<BUDGET:
        if stop or (OUT.parent/'HOLD').exists():break
        before=st['solver_queries']
        r=st['step']+1
        e.epoch=str(r-1)+'/';e.meter=[]
        start=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        solver_steps=f.steps['solver']
        d,delta,stats=round30(e,f,st)
        sec=time.monotonic()-start
        u=before+delta;n=len(d['results'])
        assert all(x['preemptions']==0 for x in e.meter) and math.isfinite(stats['grad'])
        st.update(step=r,q=st['q']+n,solver_queries=u,empty=0 if delta else st['empty']+1,sec=st['sec']+sec,
                  eval_due=u//1024>before//1024 or u==BUDGET)
        if arm in ('OctoVD','OctoCP'):
            st['no_solver_update']=0 if f.steps['solver']>solver_steps else st.get('no_solver_update',0)+1
        rec=dict(round=r,questions=st['q'],solver_queries=u,updates=dict(f.steps),unique=n,solver_samples=8*n,grad_norm=stats['grad'],
                 cost=e.meter,detail=d,sec=sec,qph=u*3600/st['sec'],train_preemptions=0,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        save(OUT/'rounds'/f'round-{r:06d}.json',rec)
        print('O30_ROUND',r,u,n,f.steps,flush=True)
        stalled=st.get('no_solver_update',0)>=20
        if r in gate or st['eval_due'] or r%8==0 or stop or st['empty']>=32 or stalled or (OUT.parent/'HOLD').exists():f.snapshot(st)
        if r in gate:
            assert f.restore(verify=True)==st
            proof=dict(round=r,queries=u,updates=f.steps,qph=rec['qph'],peak=rec['peak_gib'],preemptions=0,verified=True)
            if r==10 and (not u or not f.steps['solver']):raise RuntimeError('no solver optimization progress at R10')
            proof['solver_changed']=fingerprint()!=st['initial_solver']
            if r==10 and not proof['solver_changed']:raise RuntimeError('unchanged solver at R10')
            save(OUT/f'gate-{r:02d}.json',proof)
        if st['empty']>=32:raise RuntimeError('no countable query in 32 rounds')
        if stalled:raise RuntimeError('no solver optimization progress for 20 rounds')
        if st['eval_due']:drain();evaluate()
    drain()
    if st['solver_queries']==BUDGET:
        name=json.loads((root/'latest.json').read_text())
        assert json.loads((root/name/'meta.json').read_text())['config']==st
        assert json.loads((OUT/("panel-%06d.ok"%st['step'])).read_text())==BUDGET
        assert f.steps['solver']>0
        save(OUT/'DONE',dict(round=st['step'],questions=BUDGET,solver_queries=BUDGET,training_questions=st['q'],latest=name))
if __name__=='__main__':
    check()
    if '--check' not in sys.argv:main()
