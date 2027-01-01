"""Persistent domain runs, one seed and one benchmark per output directory."""
import gzip, json, time, signal, os, sys
from pathlib import Path
import torch
from runtime import Engine, OUT, CAP, save
LORA = os.environ.get('GB_LORA') == '1'
if LORA:
    from ppo import Online, OPTIONS, probe
else:
    from optimizer import Online
from play import initialize, azr, skill_round, revise
import voting

def evaluation(e,b,step,q,used):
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
        proof=e.meter[-1]
        if proof['limit']!=24 or proof['preemptions']!=0 or proof['restored']!=proof['before'] or proof['groups']!=len(tasks):
            raise RuntimeError('invalid online24 scheduling')
        save(target/f'{step:06}-{sp}.online24.json',proof)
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
                rec=dict(round=step,questions=q,solver_queries=used,split=fam+'_'+sp if fam else sp,total=len(subset),
                         correct=sum(z[1] for z in subset),truncated=sum(z[2] for z in subset))
                f.write(json.dumps(rec)+'\n')
                print('HELDOUT',rec)

def one(e,f,m,b,st,limit):
    f.serve()
    if m=='vd':
        from vd import vd
        return vd(e,f,b,st,limit)
    if m in ('gate','cp','gzero'):
        import arms
        return arms.gate(e,b,st,limit) if m=='gate' else getattr(arms,m)(e,f,b,st,limit)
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

def query_delta(row):
    # Count calls by prompt, independent of n. Replays without a new estimate cost one.
    totals = {'az-estimate': 0, 'az-solve': 0}
    for c in row['cost']:
        tag = c['tag'].split('/')[-1]
        if tag in totals:
            totals[tag] += c['groups']
    assert totals['az-solve'] == row['solver_samples']
    assert totals['az-estimate'] == sum(r['estimated'] for r in row['detail']['results'])
    return sum(totals.values())

def recover_queries(root, st):
    if 'solver_queries' in st:
        return st['solver_queries']
    queries = trained = 0
    for step in range(1, st['step'] + 1):
        row = json.loads((root/'rounds'/('round-%06d.json'%step)).read_bytes())
        trained += row['solver_samples']
        assert row['round'] == step and row['questions'] == trained
        queries += query_delta(row)
    assert trained == st['q']
    return queries


def main(m,b,smoke=False):
    assert m in ('azr','skill','rzero','grsp','sqlm','gate','gzero','cp','vd') and b in CAP
    OUT.mkdir(parents=True,exist_ok=True)
    config=dict(method=m,bench=b,seed=17,cap=CAP[b],G=8,lr=1e-6,kl=.001,temperature=1.,questions=BUDGET,smoke=smoke)
    if LORA:
        config.update(OPTIONS)
        if m=='vd':
            from vd import ALPHA, VOTES
            config.update(retention=ALPHA[os.environ['GB_Q23']],votes=VOTES,labels='environment',
                          curriculum_window=[.3,.7],proposals=16,curriculum_candidates=32)
        if m == 'azr':
            global initialize, azr
            if b == 'knights':
                from knight_azr import initialize, azr
            else:
                from azr_domains_v2 import initialize, azr
    config.update(admission='KA01',budget_unit='solver_queries',eval_interval=1024,eval_seqs=24,release=os.environ['OCTO_SHA'])
    if (OUT/'config.json').exists():
        old=json.loads((OUT/'config.json').read_text())
        assert old.get('questions') in (BUDGET,60_000) and dict(old,questions=BUDGET)==config
    save(OUT/'config.json',config)
    if (OUT/'DONE').exists():return
    stop=[]
    signal.signal(signal.SIGTERM,lambda *a:stop.append(True))
    e=Engine()
    f=Online(e,m in ('rzero','skill','grsp','cp','gzero','vd'))
    e.epoch='cold/'
    st=f.restore()
    if not st:
        if not (OUT/'zero.json').exists():
            evaluation(e,b,0,0,0)
            save(OUT/'zero.json',dict(proof=e.meter))
        e.meter=[]
        e.epoch='cold/'
        st=initialize(e,b,m) if m in ('azr','skill') else dict(step=0,bank=[])
        st.update(q=0,tokens=0,dry=0)
    else:
        for path in (OUT/'rounds').glob('round-*.json'):
            if int(path.stem.split('-')[-1])>st['step']:
                path.rename(path.with_suffix('.uncommitted'))
    assert m=='azr' and b in CAP
    st['solver_queries']=recover_queries(OUT,st)
    assert st['q']<=st['solver_queries']<=BUDGET
    print('QUERY_RESUME', st['step'],st['q'],st['solver_queries'],flush=True)
    if smoke:
        print('P0_RESTORE',st['step'],f.steps,flush=True)
        probe(e,f,e.chat('Explain how a function with an integer input could be tested.'))
    from archive import drain
    def evaluate():
        step=st['step']
        stamp=OUT/'eval'/('%06d.complete'%step)
        if stamp.exists():return
        drain()
        f.serve()
        e.meter=[]
        evaluation(e,b,step,st['q'],st['solver_queries'])
        save(stamp,st['solver_queries'])
        e.meter=[]
    if st.get('eval_due'):evaluate()
    start_step=st['step']
    while st['solver_queries']<BUDGET:
        st['query_left']=BUDGET-st['solver_queries']
        torch.cuda.reset_peak_memory_stats()
        t=time.monotonic()
        e.epoch=str(st['step'])+'/'
        before=st['q']
        rows,detail=one(e,f,m,b,st,min(32,BUDGET-before))
        solver=[s for s in rows if s['role'].startswith('solver')]
        n=len(detail['results'])
        assert len(solver)==n and n<=BUDGET-before
        from accept import audit
        audit(detail,rows)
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
        info=dict(round=st['step'],questions=st['q'],unique=n,solver_samples=n,estimate_samples=8*sum(detail["valid"].values()),grad_norm=stats['grad'],
                  mixed=sum(any(x['adv'] for x in solver[i:i+8]) for i in range(0,len(solver),8)) if m!='azr' else sum(0<z['h']<8 for z in detail['results']),
                  grad_norms=[stats['grad']],updates=dict(f.steps),stats=stats,cost=e.meter,solver_tokens=trained,
                  proposer_tokens=prop,probe_tokens=tokens-trained-prop,train_tokens_total=st['tokens'],
                  timing=[dict(rollout_and_proposer=gen-t,solver_update=spent)],peak_gib=torch.cuda.max_memory_allocated()/2**30)
        delta=query_delta(dict(**info,detail=detail))
        assert delta<=st.pop('query_left')
        st['solver_queries']+=delta
        info['solver_queries']=st['solver_queries']
        print('ROUND',json.dumps({k:v for k,v in info.items() if k!='cost'}))
        save(OUT/'rounds'/('round-%06d.json'%st['step']),dict(**info,detail=detail))
        e.meter=[]
        if st['dry']>=16:print('LOW_SIGNAL',st['dry'])
        # Uniform rewards are a baseline outcome. Only stop if no questions can be counted.
        # Keep the streak across restores, but give each retry a full sampling window.
        if st['empty_rounds']>=64 and (not LORA or st['step']-start_step>=64):
            f.snapshot(st)
            raise RuntimeError('no solver groups for 64 rounds')
        used=st['solver_queries']
        st['eval_due']=used//1024>(used-delta)//1024 or used==BUDGET
        r=st['step']
        if st['eval_due'] or r%16==0 or stop or r in (1,3,10):
            f.snapshot(st)
            if r in (1,3,10):
                assert f.restore(verify=True)==st
                sec=sum(sum(json.loads((OUT/'rounds'/('round-%06d.json'%i)).read_bytes())['timing'][0].values()) for i in range(1,r+1))
                gate=dict(round=r,queries=used,updates=f.steps,qph=used*3600/max(sec,.001),peak=info['peak_gib'],preemptions=0,verified=True)
                save(OUT/('gate-%02d.json'%r),gate)
                print('IN_TRAIN_GATE',gate)
                if r==10 and (not f.steps['solver'] or not used):raise RuntimeError('missing optimizer updates or solver queries')
        if stop:drain();return
        if st['eval_due']:evaluate()
    drain()
    ck=OUT/'ckpt'
    name=json.loads((ck/'latest.json').read_text())
    meta=json.loads((ck/name/'meta.json').read_text())
    assert meta['config']['q']==st['q'] and meta['config']['solver_queries']==st['solver_queries']==BUDGET and meta['config']['step']==st['step']
    assert all((ck/name/f).stat().st_size==n for f,n in meta['sizes'].items())
    scores=OUT/'evals.jsonl'
    complete={z['split'] for z in map(json.loads,scores.read_text().splitlines()) if z['questions']==st['q'] and z['round']==st['step']} if scores.exists() else set()
    if not set(['test_in','test_out'] if b=='omega6' else ['test'])<=complete:
        raise RuntimeError('missing split after external panel')
    assert f.steps['solver']>0
    save(OUT/'BUDGET_COMPLETE',dict(questions=BUDGET,solver_queries=BUDGET,training_questions=st['q'],screened_groups=BUDGET-st['q'],budget_unit='solver_queries',round=st['step'],latest=name))
    save(OUT/'DONE' ,dict(questions=st['q'],round=st['step'],latest=name,solver_queries=st['solver_queries']))

if __name__=='__main__':main(sys.argv[1],sys.argv[2],'--smoke' in sys.argv)
