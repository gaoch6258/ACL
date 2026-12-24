"""Single-card G-Zero. Phase-level reference, median and learning-rate schedule."""
import os,json,statistics,math,random,sys
from collections import Counter
from step import group
from runtime import CAP,save
from arms import dpo
from structure import answer

def shares(qs):
    # Precompute sentence BLEU-4 distances once. Average-link agglomeration.
    from heapq import heapify,heappop,heappush
    n=len(qs);w=[q.split() for q in qs]
    feats=[[Counter(zip(*(s[j:] for j in range(k)))) for k in range(1,5)] for s in w]
    def dist(i,j):
        z=min(0,1-len(w[j])/len(w[i]))
        for k in range(4):
            count=sum((feats[i][k]&feats[j][k]).values())
            if k==0 and not count:return 1.
            z+=math.log((count or .1)/max(1,len(w[i])-k))*.25
        return 1-math.exp(z)
    pool={i:[i] for i in range(n)}
    mat={(i,j):dist(i,j) for i in range(n) for j in range(i+1,n)}
    h=[(v,i,j) for (i,j),v in mat.items()]
    heapify(h)
    m=n
    while h:
        gap,i,j=heappop(h)
        if gap>=.5:break
        if i not in pool or j not in pool:continue
        a,b=pool.pop(i),pool.pop(j)
        for k in pool:
            val=(len(a)*mat[tuple(sorted((i,k)))]+len(b)*mat[tuple(sorted((j,k)))])/(len(a)+len(b))
            mat[k,m]=val;heappush(h,(val,k,m))
        pool[m]=a+b;m+=1
    return {i:len(z)/n for z in pool.values() for i in z}

def gzero(e,f,b,st,limit):
    if b in ('knights','omega6'):
        from ko_tasks import sample,rewards,audit
        from tasks_ko import answer as parse_answer
    else:
        from gz_tasks import sample,rewards,audit
        def parse_answer(b,a,x):
            return answer(b, a)
    smoke='--smoke' in sys.argv
    assert b in ('crux','erdos','knights','omega6')
    scores=[];valid=0;old=e.epoch;rounds=1 if smoke else 6
    props=[];rr=Counter()
    for j in range(rounds):
        e.epoch=old+'p'+str(j)+'/'
        p,g,v,_,_,_,d,_,bad=sample(e,f,b,'generate',128,1)
        qs=['__INVALID__']*128
        for i,q,h in v:qs[i]=q
        ss=rewards(qs,d,v)
        adv=[]
        for i in range(0,128,16):
            avg=statistics.mean(ss[i:i+16])
            adv.extend(x-avg for x in ss[i:i+16])
        props.append(f.train('proposer',group(p,g,adv,'proposer',raw=True)))
        valid+=len(v);scores.extend(ss);rr.update(bad)
    e.epoch=old+'pool/'
    target=96 if smoke else 2000
    _,_,v,ps,hs,hard,ds,meta,bad=sample(e,f,b,'regenerate',target,1)
    if not ds:raise RuntimeError('empty candidate pool')
    # No need to sample the assisted side for upper-half candidates.
    cut=statistics.median(ds.values())
    idx=[i for (i,j),val in ds.items() if val<=cut and hard[i][0]['y'].strip()]
    if not idx:raise RuntimeError('empty lower half')
    assisted=e.gen('solver',[hs[i] for i in idx],1,CAP[b])
    eligible=[];reject=Counter();logs=Counter()
    for t,i in enumerate(idx):
        _,q,h=v[i];a=hard[i][0];c=assisted[t][0]
        err,_=parse_answer(b,c,meta[i][0])
        logs['chosen_'+(err or 'valid')]+=1
        logs['blind_'+(parse_answer(b,a,meta[i][0])[0] or 'valid')]+=1
        if a['ids']==c['ids']:err='identical'
        elif c['y'].strip().lower().startswith(h.strip().lower()):err='hint_echo'
        elif len(os.path.commonprefix([q,c['y'].lstrip()]))>=30:err='question_echo'
        elif len(c['y'])>2.5*max(1,len(a['y'])):err='ratio'
        elif c['y'].lower().count('assistant')>=2:err='roles'
        if err:reject[err]+=1
        else:eligible.append(t)
    random.Random(17+st['step']).shuffle(eligible)
    take=min(limit,len(eligible))
    if take<limit or limit>=8:take-=take%8
    if not take:raise RuntimeError('fewer than one usable DPO batch')
    keep=eligible[:take];rows=[];results=[]
    for t in keep:
        i=idx[t];_,q,h=v[i]
        rows+=group(ps[i],[assisted[t][0],hard[i][0]],[1.,-1.],raw=True)
        results.append(dict(q=q,hint=h,family=meta[i][1],accepted_pairs=1,delta=[ds[i,0]]))
    stats=dpo(f,rows)
    # Diagnostics only, after the optimizer committed the preferences.
    diag=Counter()
    for m in range(0,min(24,take),6):
        ts=keep[m:m+6]
        diag.update(audit(b,st['step']+m,[meta[idx[t]] for t in ts],[hard[idx[t]] for t in ts],
                          [assisted[t] for t in ts],{(j,0):True for j in range(len(ts))}))
    f.serve()
    natural=e.gen('natural',[ps[idx[t]] for t in keep[:24]],1,CAP[b],True)
    trunc=sum(a['stop']=='length' for a, in natural)
    loops=sum(a['y'].lower().count('assistant')>=5 for a, in natural)
    reverse=sum('[::-1]' in x['q'] for x in results)
    alerts=[]
    if reverse>.8*take:alerts.append('reverse slicing')
    if loops or trunc>.2*len(natural):alerts.append('natural termination')
    if diag['wrong_to_wrong']>=.95*max(1,diag['scored']):alerts.append('uninformative pairs')
    e.epoch=old
    print('PHASE',take,diag,alerts,flush=True)
    return rows,dict(results=results,challenger=props,cut=cut,proposal_scores=scores,solver_update=stats,
        challenger_valid=valid,pool_valid=len(v),accepted_pairs=take,answer_status=logs,reverse=reverse,
        challenger_reject=rr,pool_reject=bad,pair_reject=reject,audit=diag,warning=alerts,
        natural=dict(total=len(natural),loops=loops,truncated=trunc),unique_questions=len(set(r['q'] for r in results)))

def accepted(out,st):
    w=[json.loads(p.read_bytes()) for p in sorted((out/'rounds').glob('round-??????.json'))]
    t=sum(sum(r['timing'][0].values()) for r in w)
    rate=3600*st['q']/t
    s=Counter(); z=Counter()
    for x in w:
        assert not any(p['preemptions'] for p in x['cost'])
        s.update(x['detail']['audit']);z.update(x['detail']['natural'])
    save(out/'health.json',dict(rate=rate,diagnostics=s,natural=z))
    return (len(w)>=2 and rate>=110 and s['scored']>0 and z['loops']==0 and z['truncated']<=.2*z['total'] and
        s['scored']>s['wrong_to_wrong'] and all(x['detail']['challenger'][0]['grad']>0 and
        x['stats']['grad']>0 for x in w) and w[-1]['stats']['margin_change']>0)

