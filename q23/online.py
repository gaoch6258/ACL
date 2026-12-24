"""Persistent domain runs, one seed and one benchmark per output directory."""
import gzip, json, time, signal, os, sys
from pathlib import Path
import torch
from runtime import Engine, OUT, CAP, save
LORA = os.environ.get('GB_LORA') == '1'
if LORA:
    if os.getenv("SOC_PPO")=="1":
        from soc_ppo import Online, OPTIONS, probe
    else:
        from lora_online import Online, OPTIONS
else:
    from optimizer import Online
from play import initialize, azr, skill_round, revise
import voting

def evaluation(e,b,step,q):
    from heldout import Panel
    env=Panel(b)
    e.epoch='eval/'
    target=OUT/'eval'
    target.mkdir(exist_ok=True)
    for sp in (['test_in','test_out'] if b=='omega6' else ['test']):
        tasks=env.holdout(sp)
        assert len(tasks)==dict(knights=500,crux=800,erdos=296,omega6=600 if sp=='test_in' else 300)[b]
        ps=[env.solver_prompt(t) for t in tasks]
        prefix=''
        if b=='knights' and os.getenv('GB_Q23'):
            from contracts import knight_input,PREFILL
            ps=list(map(knight_input,ps))
            prefix=PREFILL
        rows=e.gen(sp,[p if isinstance(p,str) else e.chat(p) for p in ps],1,CAP[b],True)
        if os.getenv("SOC8_CRUX")=="1":
            evidence=e.meter[-1]
            if (evidence['eval_seqs']!=24 or evidence['preemptions']!=0
                    or evidence['restored_seqs']!=evidence['train_seqs']
                    or evidence['groups']!=len(tasks)):
                raise RuntimeError("8B CRUX evaluation failed scheduling or completeness checks")
            save(target/f'{step:06}-{sp}.online24.json',dict(
                round=step,questions=q,split=sp,requests=evidence['groups'],
                max_seqs=evidence['eval_seqs'],preemptions=evidence['preemptions'],
                train_max_seqs=evidence['train_seqs'],restored=evidence['restored_seqs']))
        items=[]
        with gzip.open(target/f'{step:06}-{sp}.answers.jsonl.gz','wt') as f:
            for t,(a,) in zip(tasks,rows):
                hit=bool(env.grade(t,prefix+a['y']).correct)
                items.append((t.key,hit,a['stop']=='length'))
                f.write(json.dumps(dict(id=t.key,correct=hit,truncated=items[-1][2],output=a['y'],assistant_prefill=prefix))+'\n')
        save(target/f'{step:06}-{sp}.json',items)
        with open(OUT/'evals.jsonl','a') as f:
            for fam in (['']+list(env.families) if b=='omega6' else ['']):
                subset=[z for z in items if not fam or z[0].startswith(fam+':')]
                rec=dict(round=step,questions=q,split=fam+'_'+sp if fam else sp,total=len(subset),
                         correct=sum(z[1] for z in subset),truncated=sum(z[2] for z in subset))
                f.write(json.dumps(rec)+'\n')
                print('HELDOUT',rec)

def one(e,f,m,b,st,limit):
    f.serve()
    if m=='vd':
        from vd import vd
        return vd(e,f,b,st,limit)
    if m=='gate':
        from soc import gate
        return gate(e,b,st,limit)
    if m in ('cp','gzero'):
        import arms
        return getattr(arms,m)(e,f,b,st,limit)
    if m=='azr':
        return azr(e,b,st,limit)
    if m=='skill':
        f.serve('proposer')
        x,d=skill_round(e,b,st,24,'proposer',switch=f.serve)
        update=f.train('proposer',x)
        f.serve('proposer')
        y,log=skill_round(e,b,st,limit,'solver',switch=f.serve)
        log.update(challenger=update,feedback=d)
        if (st['step']+1)%4==0:
            f.serve('base')
            log['added']=revise(e,b,st,d['results']+log['results'])
            f.serve()
        return y,log
    return voting.play(m,b,e,f,st,limit)

BUDGET=30_000

def main(m,b,smoke=False):
    assert m in ('azr','skill','rzero','grsp','sqlm','gate','gzero','cp','vd') and b in CAP
    soc_ppo=os.getenv("SOC_PPO")=="1"
    soc8=os.getenv("SOC8_CRUX")=="1"
    if soc8 and not (soc_ppo and LORA and m=="gate" and b=="crux" and os.getenv("GB_Q23")=="8"):
        raise ValueError("invalid 8B CRUX entry")
    if soc_ppo and not (LORA and m=="gate" and (os.getenv("GB_Q23")=="4" or soc8)):
        raise ValueError("invalid SoC PPO entry")
    OUT.mkdir(parents=True,exist_ok=True)
    config=dict(method=m,bench=b,seed=17,cap=CAP[b],G=8,lr=1e-6,kl=.001,temperature=.8,questions=BUDGET,smoke=smoke)
    if LORA:
        config.update(OPTIONS)
        if m=='vd':
            from vd import ALPHA, VOTES, PAIRED, EARLY
            if PAIRED and not smoke:raise ValueError('paired diagnostic requires --smoke')
            config.update(revision='vd-env-v2',early=EARLY,paired=PAIRED,
                          train_seq=int(os.getenv('MAX_SEQ','24')),eval_seq=24, reward_floor=0)
            config.update(retention=ALPHA[os.environ['GB_Q23']],votes=VOTES,labels='environment',
                          curriculum_window=[.3,.7],proposals=16,curriculum_candidates=32)
        if m=='gate':
            config.update(revision=OPTIONS.get('revision','soc-exec-hard-v2'),pool_cap=16384,seed_target=32,
                          difficulty=8,proposer_group=16,solver_reward='binary')
        if m == 'azr':
            global initialize, azr
            if b == 'knights':
                from knight_azr import initialize, azr
            else:
                from azr_domains_v2 import initialize, azr
    if soc8:
        config.update(train_seq=int(os.environ['MAX_SEQ']),eval_seq=24,eval_interval=1024)
    if (OUT/'config.json').exists():
        old=json.loads((OUT/'config.json').read_text())
        assert old.get('questions') in (BUDGET,60_000) and dict(old,questions=BUDGET)==config
    save(OUT/'config.json',config)
    if (OUT/'DONE').exists():return
    stop=[]
    signal.signal(signal.SIGTERM,lambda *a:stop.append(True))
    if m in ('vd','gate') and not LORA:raise ValueError('LoRA only')
    if m=='vd':
        os.environ.setdefault('MAX_SEQ','24')
        if int(os.environ['MAX_SEQ'])<24:raise ValueError('need >=24 for VD eval')
    e=Engine()
    e.limit_eval = (m=='vd' or soc8)
    f=Online(e,m in ('rzero','skill','grsp','cp','gzero','vd'))
    if soc_ppo and smoke:probe(e,f,e.chat('Give an example of a small integer.'))
    e.epoch='cold/'
    st=f.restore()
    if not st:
        st=initialize(e,b,m) if m in ('azr','skill') else dict(step=0,bank=[])
        st.update(q=0,tokens=0,dry=0)
    else:
        for path in (OUT/'rounds').glob('round-*.json'):
            if int(path.stem.split('-')[-1])>st['step']:
                path.rename(path.with_suffix('.uncommitted'))
    assert st['q']<=BUDGET
    pending=OUT/'online24-pending.json'
    if soc8 and not smoke and pending.is_file():
        proof=json.loads(pending.read_text())
        if st['step'] < proof['round'] and st['q'] < proof['questions']:
            pending.rename(pending.with_suffix('.uncommitted'))
    if soc8 and not smoke and pending.is_file():
        proof=json.loads(pending.read_text())
        if proof!={'round':st['step'],'questions':st['q']}:
            raise RuntimeError("pending online24 evaluation does not match restored checkpoint")
        evals=OUT/'evals.jsonl'
        published=(evals.is_file() and any(
            (z.get('round'),z.get('questions'),z.get('total'))==(st['step'],st['q'],800)
            for z in map(json.loads,evals.read_text().splitlines())))
        if not published:
            evaluation(e,b,st['step'],st['q'])
            e.meter=[]
        pending.unlink()
    start_step=st['step']
    while st['q']<BUDGET:
        torch.cuda.reset_peak_memory_stats()
        t=time.monotonic()
        e.epoch=str(st['step'])+'/'
        before=st['q']
        rows,detail=one(e,f,m,b,st,min(2 if smoke and not soc_ppo else 32,BUDGET-before))
        solver=[s for s in rows if s['role'].startswith('solver')]
        n=len(detail['results'])
        assert len(solver)==8*n and n<=BUDGET-before
        gen=time.monotonic()
        stats=detail['solver_update'] if 'solver_update' in detail else f.train('solver',rows)
        spent=time.monotonic()-gen
        st['step']+=1
        st['q']+=n
        st['dry']=0 if any(x['adv'] for x in solver) else st['dry']+1
        st['empty_rounds']=0 if n else st.get('empty_rounds',0)+1
        tokens=sum(x['tokens'] for x in e.meter)
        st['tokens']+=tokens
        trained=sum(len(s['ids']) for s in solver)
        prop=sum(x['tokens'] for x in e.meter if x['tag'].split('/')[-1] in ('az-propose','skill-proposer','skill-solver','generate','regenerate','revise'))
        info=dict(round=st['step'],questions=st['q'],unique=n,solver_samples=len(solver),grad_norm=stats['grad'],
                  mixed=sum(any(x['adv'] for x in solver[i:i+8]) for i in range(0,len(solver),8)) if m!='azr' else sum(0<z['h']<8 for z in detail['results']),
                  grad_norms=[stats['grad']],updates=dict(f.steps),stats=stats,cost=e.meter,solver_tokens=trained,
                  proposer_tokens=prop,probe_tokens=tokens-trained-prop,train_tokens_total=st['tokens'],
                  timing=[dict(rollout_and_proposer=gen-t,solver_update=spent)],peak_gib=torch.cuda.max_memory_allocated()/2**30)
        print('ROUND',json.dumps({k:v for k,v in info.items() if k!='cost'}))
        save(OUT/'rounds'/('round-%06d.json'%st['step']),dict(**info,detail=detail))
        e.meter=[]
        if st['dry']>=16:print('LOW_SIGNAL',st['dry'])
        # Uniform rewards are a baseline outcome. Only stop if no questions can be counted.
        # Keep the streak across restores, but give each retry a full sampling window.
        if st['empty_rounds']>=64 and (not LORA or st['step']-start_step>=64):
            f.snapshot(st)
            raise RuntimeError('no solver groups for 64 rounds')
        interval=1000 if LORA and b=='omega6' else 1024
        due=st['q']//interval>before//interval or st['q']==BUDGET
        if soc_ppo and smoke:
            f.snapshot(st)
            assert f.restore(verify=True)==st
            if start_step==0:
                print('SOC_RELOAD_REQUIRED')
                return
            from soc_trial import accept
            accepted=accept(OUT,st,commit=not soc8)
            if accepted:
                if soc8:
                    evaluation(e,b,st['step'],st['q'])
                    save(OUT/'PASS',accepted)
                return
            if st['step']>=10:raise RuntimeError('SoC trial needs review')
        elif smoke:
            if f.steps['solver'] and not (OUT/'ckpt/latest.json').exists():
                f.snapshot(st)
                assert f.restore(verify=True)==st
                assert f.restore()==st
            elif f.steps['solver']>=2:
                print('RESUME_OK',m,b,st['q'],f.steps)
                return
        elif due or st['step']%64==0 or stop or st['step']==8 or (LORA and st['step']==1):
            if st['q']==BUDGET:f.snapshot(st)
            if due:
                f.serve()
                if soc8:
                    save(pending,dict(round=st['step'],questions=st['q']))
                    f.snapshot(st)
                evaluation(e,b,st['step'],st['q'])
                if soc8:
                    pending.unlink()
                e.meter=[]
            f.snapshot(st)
            if LORA and st['step']==1:
                f.restore(verify=True)
        if stop:return
        if not smoke and st['step']-start_step>=384 and st['q']<BUDGET and not f.local:
            f.snapshot(st)
            sys.exit(75)
    ck=OUT/'ckpt'
    name=json.loads((ck/'latest.json').read_text())
    meta=json.loads((ck/name/'meta.json').read_text())
    assert meta['config']['q']==st['q']==BUDGET and meta['config']['step']==st['step']
    assert all((ck/name/f).stat().st_size==n for f,n in meta['sizes'].items())
    scores=OUT/'evals.jsonl'
    complete={z['split'] for z in map(json.loads,scores.read_text().splitlines()) if z['questions']==BUDGET} if scores.exists() else set()
    if not set(['test_in','test_out'] if b=='omega6' else ['test'])<=complete:
        f.serve()
        evaluation(e,b,st['step'],st['q'])
    save(OUT/'DONE',dict(questions=st['q'],round=st['step'],latest=name))

if __name__=='__main__':main(sys.argv[1],sys.argv[2],'--smoke' in sys.argv)
