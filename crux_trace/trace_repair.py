"""CRUX train-only solver prompt repair for AZR P0. No external dataset."""
from pathlib import Path
import ast, hashlib, json, os, random, re, sys, statistics
from collections import Counter

BASE = 'Predict the exact return value of this Python call. Trace the function step by step, then give the exact Python literal in <answer>...</answer>.'
STEPS = {
 'short': 'Before the final answer, write a short execution trace. Follow the actual input through the code, including changing variables and any branch taken. Then put only the resulting Python literal in <answer>...</answer>.',
 'state': 'First record the input. Next show the key variable values after each operation or loop iteration, using compact rows of the form variable = value. Finish with the exact Python return value inside <answer>...</answer>.'
}
def variant(prompt,arm):
    if arm=='original':return prompt
    assert prompt.count(BASE)==1
    return prompt.replace(BASE,STEPS[arm],1)

def training_tasks(root,step,count=120):
    # Sample across earlier and recent model-generated training rounds.
    rng=random.Random(17)
    ids=list(range(1,step+1))
    rng.shuffle(ids)
    seen=set()
    pools=[[],[]]
    for i in ids:
        p=root/'rounds'/('round-%06d.json'%i)
        if not p.is_file():continue
        for rec in json.loads(p.read_bytes())['detail']['results']:
            if rec['kind']!='deduction' or rec.get('replayed'):continue
            t=rec['t'];k=json.dumps(t['x'],sort_keys=True)
            if k in seen or len(k)>1400:continue
            seen.add(k)
            try:tree=ast.parse(t['x']['code'])
            except (ValueError,SyntaxError,RecursionError):continue
            complex_=int(any(isinstance(x,(ast.For,ast.While,ast.If,ast.comprehension,ast.IfExp)) for x in ast.walk(tree)))
            pools[complex_].append(t)
        if min(map(len,pools))>=count//2 or len(seen)>1200:break
    for p in pools:rng.shuffle(p)
    rows=[t for p in pools for t in p[:count//2]]
    rows.extend([t for p in pools for t in p[count//2:]][:count-len(rows)])
    assert len(rows)==count
    rng.shuffle(rows)
    return rows

def probe(root,report):
    import torch
    from runtime import Engine,OUT,save
    from ppo import Online
    import azr_domains_v2 as domain
    assert root==OUT and root.name=='q23p0-8b-azr-crux'
    e=Engine();f=Online(e,False)
    st=f.restore()
    assert st and st['q']>0 and st['step']>0
    torch.set_grad_enabled(False)
    ts=training_tasks(root,st['step'])
    result=dict(round=st['step'],questions=st['q'],solver_steps=f.steps['solver'],sample_size=len(ts),
        train_sample_sha=hashlib.sha256(json.dumps(ts,sort_keys=True).encode()).hexdigest(),arms={})
    e.epoch='train_probe/'
    ps=[domain.ask(e,'crux','deduction',t) for t in ts]
    for name in ['original',*STEPS]:
        responses=[r[0] for r in e.gen(name,[variant(p,name) for p in ps],1,512,True)]
        values=[domain.reward('crux','deduction',t,a) for t,a in zip(ts,responses)]
        hits=[int(x==1.) for x in values]
        if name=='original':control=hits
        m=result['arms'][name]=dict(correct=sum(hits),truncated=sum(x['stop']=='length' for x in responses),
              malformed=sum(x==-1 for x in values),median_chars=statistics.median(len(x['y']) for x in responses),
              direct=sum(x['y'].lstrip().startswith('<answer>') for x in responses),
              wins=sum(x>y for x,y in zip(hits,control)),losses=sum(x<y for x,y in zip(hits,control)))
        print('TRAIN_PROBE',name,m,flush=True)
    result['choice']=choose(result['arms'])
    save(report,result)

def choose(arms):
    base=arms['original']
    good=[k for k in STEPS if arms[k]['correct']>base['correct'] and
        arms[k]['direct']<base['direct'] and arms[k]['truncated']<=base['truncated'] and
        arms[k]['malformed']<=base['malformed']]
    return max(good,key=lambda k:(arms[k]['correct'],-arms[k]['truncated'])) if good else 'original'

def install(arm):
    import azr_domains_v2 as d
    orig=d.ask
    def ask(e,b,k,t):
        p=orig(e,b,k,t)
        return variant(p,arm) if b=='crux' and k=='deduction' else p
    d.ask=ask

def train(arm,trial):
    from runtime import OUT
    import online
    assert arm in STEPS
    assert (OUT.name=='q23p0-8b-azr-crux' and not trial) or (OUT.name=='isolated' and trial)
    install(arm)
    online.main('azr','crux',smoke=trial)

if __name__=='__main__':
    if sys.argv[1]=='probe':probe(Path(os.environ['GB_OUT']),Path(sys.argv[2]))
    elif sys.argv[1] in ('trial','train'):train(sys.argv[2],sys.argv[1]=='trial')
    else:raise ValueError('mode')
