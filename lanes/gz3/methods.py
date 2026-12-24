"""Reduced-batch checks, with no access to held-out inputs or RSI training modules."""
import json
import math
from collections import Counter
from runtime import OUT, CAP, save
from step import group
from propose import question, TOPIC
from votes import solved, answer

def load(m,b):
    return json.loads((OUT/'screen'/f'{m}-{b}.json').read_text())

def done(label):
    return (OUT/'updates'/(label+'.json')).exists() and (OUT/'weights'/(label+'.safetensors')).exists()

def vote_group(t):
    return group(t['prompt'],t['ans'],[int(bool(t['vote']) and x==t['vote']) for x in t['choices']])

def sqlm(e,f,b):
    data=load('sqlm',b)
    r=[0.]*len(data['g'])
    train=[]
    for t in data['tasks']:
        r[t['i']]=float(1<t['h']<len(t['ans']))
        train.extend(vote_group(t))
    train+=group(data['prompt'],data['g'],r,'proposer')
    save(OUT/'audit'/('sqlm-'+b+'.json'),dict(proposal_rewards=r,groups=len(data['tasks'])))
    f.update('sqlm-'+b,train)

def cluster_share(texts):
    # R-Zero sentence BLEU-4 (method1 smoothing) and average-link at distance 0.5.
    def dist(a,b):
        x,y=texts[min(a,b)].split(), texts[max(a,b)].split()
        if not x or not y: return 1.
        log_score=min(0,1-len(y)/len(x))
        for n in range(1,5):
            ng=lambda z:Counter(tuple(z[j:j+n]) for j in range(len(z)-n+1))
            hit=sum((ng(x)&ng(y)).values())
            if n==1 and not hit: return 1.
            log_score+=.25*math.log((hit or .1)/max(1,len(x)-n+1))
        return 1-math.exp(log_score)
    pool=[[i] for i in range(len(texts))]
    while len(pool)>1:
        gap,i,j=min((sum(dist(a,b) for a in l for b in r)/(len(l)*len(r)),i,j)
                    for i,l in enumerate(pool) for j,r in enumerate(pool) if i<j)
        if gap>=.5: break
        pool[i]+=pool.pop(j)
    return {i:len(l)/len(texts) for l in pool for i in l}

def rzero(e,f,b):
    name='rzero-'+b
    data=load('rzero',b)
    scores=[-1.]*len(data['g'])
    penalties=cluster_share([t['q'] for t in data['tasks']])
    for j,t in enumerate(data['tasks']):
        p=t['h']/10
        scores[t['i']]=min(p,1-p)-penalties[j]
    if not done(name+'-challenger'):
        f.update(name+'-challenger',group(data['prompt'],data['g'],scores,'proposer'))
    for idx in range(4):
        f.use(name+'-challenger')
        batch=e.gen(name+'-rebuild'+str(idx),[data['prompt']],8,768)[0]
        f.use()
        ts=solved(e,'rzero',b,data['prompt'],batch,'filter'+str(idx))
        selected=[t for t in ts if 3<=t['h']<=7]
        if not selected: continue
        rows=e.gen(name+'-train'+str(idx),[t['prompt'] for t in selected],8,CAP[b])
        samples=[]
        for t,g in zip(selected,rows):
            samples+=group(t['prompt'],g,[int(answer(x['y'])==t['vote']) for x in g])
        if not any(s['adv'] for s in samples): continue
        save(OUT/'audit'/(name+'.json'),dict(challenger=scores,regeneration=idx+1,
             filtered=[(t['q'],t['vote'],t['h']) for t in selected],groups=len(selected)))
        f.update(name,samples)
        return
    raise RuntimeError('no mixed post-filter group after 4 refill batches')

def grsp(e,f,b):
    name='grsp-'+b
    data=load('grsp',b)
    seen=set()
    pool=[]
    def add(ts):
        for t in ts:
            k=' '.join(t['q'].lower().split())
            if k not in seen and t['h']:
                seen.add(k)
                pool.append(t)
    add(data['tasks'])
    probes=[t for t in pool if t['h'] in (1,2)][:6]
    for i in range(6):
        if len(probes)>=2: break
        boot=e.chat('Write a very difficult, fully specified, original problem for an expert to solve. '
                    'Subject: '+TOPIC[b]+' Put the question inside <question>...</question> and your final answer inside '
                    r'\boxed{...}. Do not explain.')+'<question>\n'

        gs=e.gen(name+'-bootstrap'+str(i),[boot],12,768)[0]
        extra=solved(e,'grsp',b,boot,gs,'bootstrap'+str(i))
        for t in extra: t['bank_only']=True
        add(extra)
        probes=[t for t in pool if t['h'] in (1,2)][:6]
    if len(probes)<2:
        # Recover the same self-written questions in LaTeX wrapping. Do not change labels.
        for i in range(6):
            gs=e.gen(name+'-bootstrap'+str(i),[boot],12,768)[0]
            recovered=[dict(x,y=x['y'].replace(r'\end{question}','</question>')) for x in gs
                       if r'\end{question}' in x['y'] and '</question>' not in x['y']]
            extra=solved(e,'grsp',b,boot,recovered,'latex'+str(i))
            for t in extra: t['bank_only']=True
            add(extra)
            probes=[t for t in pool if t['h'] in (1,2)][:6]
            if len(probes)>=2: break
    # Never use the frontier panel as gradient samples. Scale k down only for a tiny pilot panel.
    assert len(probes)>=2, ('insufficient frontier',len(probes))
    cand=[t for t in pool if not t.get('bank_only') and t not in probes]
    assert len(cand)>1,len(cand)
    def solution(t):
        return t['ans'][t['choices'].index(t['vote'])]['y']
    pairs=[]
    for c in [None]+cand:
        for t in probes:
            msgs=[]
            if c:
                msgs=[dict(role='user',content=c['q']),dict(role='assistant',content=solution(c))]
            msgs.append(dict(role='user',content=t['q']))
            s=solution(t).split('</think>')[-1].strip()
            # Non-thinking checkpoint. Measure the final derivation tail in context.
            prefix,tail=s[:-220],s[-220:]
            pairs.append((e.chat(msgs)+prefix,tail))
    ll=f.probe_logp(pairs)
    n=len(probes)
    k=min(4,n-1)
    gain=[[ll[(i+1)*n+j]-ll[j] for j in range(n)] for i in range(len(cand))]
    vals=[sum(sorted(z,reverse=True)[:k])/k for z in gain]
    weights=[max(0,x-sum(vals)/len(vals)) for x in vals]
    assert sum(weights)>0
    prop=group(data['prompt'],[data['g'][c['i']] for c in cand],weights,'proposer',raw=True)
    f.update(name+'-proposer',prop)
    chosen=sorted(range(len(cand)),key=vals.__getitem__,reverse=True)[:math.ceil(.6*len(cand))]
    samples=[]
    for j in range(3):
        gs=e.gen(name+'-train'+str(j),[cand[i]['prompt'] for i in chosen],8,CAP[b])
        for i,g in zip(chosen,gs):
            samples+=group(cand[i]['prompt'],g,[int(answer(x['y'])==cand[i]['vote']) for x in g])
        if any(s['adv'] for s in samples): break
    save(OUT/'audit'/(name+'.json'),dict(probes=[(t['q'],t['h']) for t in probes],candidate=[t['q'] for t in cand],
         k=k,gains=gain,rwr=weights,selected=chosen,groups=len(samples)//8))
    f.update(name,samples)
    f.use(name+'-proposer')
    p=question(e,'grsp',b,[cand[i]['q'] for i in chosen[:2]])
    e.gen(name+'-next',[p],2,768)
    f.use()
