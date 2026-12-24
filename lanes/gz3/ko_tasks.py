"""GZ2. No environment score participates in training."""
import math,statistics,random,json,os
from collections import Counter
from runtime import CAP
from step import group
from methods import cluster_share
from official_parse import extract_qh
from arms import dpo
from tasks_ko import prompt,canonical,ask,answer,prefix_for,audit_gold

def rewards(qs,ds,valid):
    from phased import shares
    share=shares(qs)
    out=[-1.]*len(qs)
    for i,(k,q,h) in enumerate(valid):
        if (i,0) in ds:
            out[k]=max(-5.,ds[i,0])-.03*max(0,len(h)-200)/100
    return [s-share[i] for i,s in enumerate(out)]

def sample(e,f,b,tag,n,count):
    f.serve('proposer')
    prefix=prefix_for(b)
    p=e.chat(prompt(b))+prefix
    g=[x for batch in e.gen(tag,[p]*(n//16),16,768) for x in batch]
    valid=[];meta=[];reject=Counter()
    for i,a in enumerate(g):
        q,h=extract_qh(prefix+a['y'])
        if any((prefix+a['y']).count(t)!=1 for t in ('<question>','</question>','<hint>','</hint>')) or not q or not h or a['stop']=='length':
            reject['format']+=1;continue
        try:s,x,fam=canonical(b,q,h)
        except (ValueError,KeyError,TypeError,SyntaxError,OverflowError,RecursionError) as err:
            reason=str(err)
            reject[reason if reason.isidentifier() and len(reason)<25 else 'syntax']+=1;continue
        valid.append((i,s,h));meta.append((x,fam))
    f.serve()
    ps=[ask(e,b,q) for _,q,_ in valid]
    hs=[ask(e,b,q,h) for _,q,h in valid]
    hard=e.gen(tag+'-hard',ps,count,CAP[b]) if ps else []
    ds=f.delta(ps,hs,hard)
    assert all(math.isfinite(v) for v in ds.values())
    return p,g,valid,ps,hs,hard,ds,meta,reject

def audit(b,step,meta,hard,assisted,masks):
    # No torch RNG, gradients, labels or answers go back into the sampling pipeline.
    audit=Counter()
    for i in random.Random(17+step).sample(range(len(meta)),min(6,len(meta))):
        try:y=audit_gold(b,meta[i][0])
        except Exception:
            audit['unscored']+=1;continue
        audit['scored']+=1
        for j,(a,c) in enumerate(zip(hard[i],assisted[i])):
            def hit(o):
                err,v=answer(b,o,meta[i][0])
                return not err and v==y
            key=('right' if hit(a) else 'wrong')+'_to_'+('right' if hit(c) else 'wrong')
            audit[key]+=1
            if masks.get((i,j)):audit['kept_'+key]+=1
    return audit

