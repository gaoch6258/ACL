"""GZ2. No environment score participates in training."""
import math,statistics,random,json,os
from collections import Counter
from runtime import CAP
from step import group
from methods import cluster_share
from official_parse import extract_qh
from arms import dpo
from structure import prompt,canonical,ask,answer,typed,audit_gold

def rewards(qs,ds,valid):
    share=cluster_share(qs)
    out=[-1.]*len(qs)
    for i,(k,q,h) in enumerate(valid):
        if (i,0) in ds:
            out[k]=max(-5.,ds[i,0])-.03*max(0,len(h)-200)/100
    return [s-share[i] for i,s in enumerate(out)]

def sample(e,f,b,tag,n,count):
    f.serve('proposer')
    prefix='<question>\ndef f(' if b=='crux' else '<question>{"n":'
    p=e.chat(prompt(b))+prefix
    g=e.gen(tag,[p],n,768)[0]
    valid=[];meta=[];reject=Counter()
    for i,a in enumerate(g):
        q,h=extract_qh(prefix+a['y'])
        if not q or not h or a['stop']=='length':
            reject['format']+=1;continue
        try:s,x,fam=canonical(b,q,h)
        except (ValueError,KeyError,TypeError,SyntaxError,OverflowError,RecursionError) as err:
            reason=str(err)
            reject[reason if reason.isidentifier() and len(reason)<25 else 'syntax']+=1;continue
        valid.append((i,s,h));meta.append((x,fam))
    f.serve()
    after='<think>\n\n</think>\n\n' if b=='erdos' else ''
    ps=[e.chat(ask(b,q))+after for _,q,_ in valid]
    hs=[e.chat(ask(b,q,h))+after for _,q,h in valid]
    hard=e.gen(tag+'-hard',ps,count,CAP[b]) if ps else []
    ds=f.delta(ps,hs,hard)
    assert all(math.isfinite(v) for v in ds.values())
    return p,g,valid,ps,hs,hard,ds,meta,reject

def audit(b,step,meta,hard,assisted,masks):
    # No torch RNG, gradients, labels or answers go back into the sampling pipeline.
    audit=Counter()
    for i in random.Random(17+step).sample(range(len(meta)),min(6,len(meta))):
        try:y=typed(audit_gold(b,meta[i][0]))
        except Exception:
            audit['unscored']+=1;continue
        audit['scored']+=1
        for j,(a,c) in enumerate(zip(hard[i],assisted[i])):
            def hit(o):
                err,v=answer(b,o)
                return not err and typed(v)==y
            key=('right' if hit(a) else 'wrong')+'_to_'+('right' if hit(c) else 'wrong')
            audit[key]+=1
            if masks.get((i,j)):audit['kept_'+key]+=1
    return audit

def gzero(e,f,b,st,limit):
    p,g,valid,_,_,_,ds,_,rej=sample(e,f,b,'generate',8,1)
    qs=['__INVALID__']*len(g)
    for i,q,h in valid:qs[i]=q
    scores=rewards(qs,ds,valid)
    avg=statistics.mean(scores)
    prop=f.train('proposer',group(p,g,[s-avg for s in scores],'proposer',raw=True))
    _,_,v,ps,hs,hard,ds,meta,bad=sample(e,f,b,'regenerate',32,4)
    assisted=e.gen('solver',hs,4,CAP[b]) if hs else []
    cut=statistics.median(ds.values()) if ds else None
    rows=[];results=[];reject=Counter();masks={};logs=Counter()
    for i,(_,q,h) in enumerate(v):
        keep=[];answers=[]
        for j,(a,c) in enumerate(zip(hard[i],assisted[i])):
            err,_=answer(b,c)
            logs['chosen_'+(err or 'valid')]+=1
            logs['blind_'+(answer(b,a)[0] or 'valid')]+=1
            if (i,j) not in ds or ds[i,j]>cut:err='delta'
            elif a['ids']==c['ids']:err='identical'
            elif c['y'].strip().lower().startswith(h.strip().lower()):err='hint_echo'
            elif len(os.path.commonprefix([q,c['y'].lstrip()]))>=30:err='question_echo'
            elif len(c['y'])>2.5*max(1,len(a['y'])):err='ratio'
            if err:reject[err]+=1
            keep.append(int(not err));answers.extend([c,a])
            masks[i,j]=not err
        if not sum(keep):continue
        rows+=group(ps[i],answers,[u for x in keep for u in (x,-x)],raw=True)
        results.append(dict(q=q,hint=h,family=meta[i][1],accepted_pairs=sum(keep),mask=keep,delta=[ds.get((i,j)) for j in range(4)]))
        if len(results)>=limit:break
    stats=dpo(f,rows)
    if os.getenv("GZ_CHECK") and v:
        # Compact on-node diagnostics of the first generated pair per question.
        from runtime import save,OUT
        save(OUT/'debug'/('sample-%06d.json'%st['step']),[dict(q=q,h=h,a=hard[i][0]['y'][:260],c=assisted[i][0]['y'][:260]) for i,(_,q,h) in enumerate(v)])
    diag=audit(b,st['step'],meta,hard,assisted,masks)
    print('GZ2',len(valid),len(v),len(results),stats['live']//2,dict(rej),dict(bad),dict(reject),dict(diag),flush=True)
    return rows,dict(results=results,challenger=prop,cut=cut,proposal_scores=scores,solver_update=stats,
            challenger_valid=len(valid),pool_valid=len(v),accepted_pairs=stats['live']//2,answer_status=logs,
            challenger_reject=rej,pool_reject=bad,pair_reject=reject,audit=diag,unique_questions=len(set(r['q'] for r in results)))

def accepted(out,st):
    w=[json.loads(p.read_bytes()) for p in sorted((out/'rounds').glob('round-??????.json'))]
    good=[r for r in w if r['detail']['challenger_valid'] and r['detail']['challenger']['grad']>0
          and r['stats']['grad']>0 and r['stats'].get('margin_change',0)>0]
    return len(w)>=3 and len(good)>=2 and good[-1]['round']==st['step'] and st['q']>=8
