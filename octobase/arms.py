"""Single-domain ports of GG+exec, G-Zero and CP. No held-out or Direct imports."""
import ast, math, os, random, re, statistics, zlib
from collections import Counter
from runtime import CAP
from step import group
from methods import cluster_share
from propose import TOPIC
from contracts import response, knight_prompt

def instruction(b):
    return TOPIC[b] if b!='knights' else ('Knights and Knaves. Use distinct English first names. Each person is either a truthful knight or a lying knave. Give each statement and ask for the unique identity of every person.')

def solve_prompt(e,b,q,h=''):
    text=q+('\nHint: '+h if h else '')
    if b=='knights':return knight_prompt(text)
    if b=='crux':
        return e.chat(text+'\nTrace the function on the specified input. Write exactly one Python literal '
                      'for the result inside <answer>...</answer>.')
    return e.chat(text+'\nGive a concise solution and put only the final answer in '+r'\boxed{...}.')

def gate(e,b,st,limit):
    import azr_domains_v2 as d
    import knight_azr as k
    rng=random.Random(17+st['step'])
    # Strict GG+exec uses forward tasks only. No rejected problem reaches Solver.
    families=d.FAMILIES.get(b,('knights',))
    jobs=[]
    for j in range(32):
        family=families[(j+st['step'])%len(families)]
        pool=st.setdefault('references',{}).get(family,[])
        refs=rng.sample(pool,min(4,len(pool)))
        p=k.propose(e,'deduction',refs) if b=='knights' else d.propose(e,b,'deduction',family,refs)
        jobs.append((family,p))
    props=e.gen('generate',[p for _,p in jobs],1,768)
    solved=[];scores={}
    for i,((family,p),(a,)) in enumerate(zip(jobs,props)):
        t,bad=k.validate(a,rng) if b=='knights' else d.validate(b,family,a,rng)
        if not t:
            scores[i]=bad
            continue
        bank=st['references'].setdefault(family,[])
        bank.append(dict(x=t['x']))
        del bank[:-128]
        sp=k.ask(e,'deduction',t) if b=='knights' else d.ask(e,b,'deduction',t)
        solved.append((i,sp,t))
        if len(solved)>=limit:break
    gs=e.gen('solver',[p for _,p,_ in solved],8,CAP[b]) if solved else []
    rows=[];results=[]
    for (i,p,t),g in zip(solved,gs):
        rs=[k.reward('deduction',t,a) if b=='knights' else d.reward(b,'deduction',t,a) for a in g]
        h=rs.count(1.); scores[i]=1-h/8 if h else 0.
        results.append(dict(t=t,h=h,malformed=rs.count(-1.)))
        rows+=group(p,g,rs)
    from step import normalize
    for i,adv in zip(scores,normalize(list(scores.values()))):
        rows+=group(jobs[i][1],props[i],[adv],'proposer',raw=True)
    return rows,dict(results=results,proposal_scores=list(scores.values()),gate='execution')

def generate(e,f,b,tag,n,hints=False):
    f.serve('proposer')
    spec=('Follow it with <hint>one useful strategy without the answer</hint>.' if hints else 'Do not answer the problem.')
    topic=instruction(b)
    if b=='crux':
        topic+=' Provide one short deterministic Python function and an explicit literal input. Avoid constant-return functions and require tracing or computation on that input.'
    p=e.chat('Design a new challenging, fully specified question about '+topic+' Write <question>the full question</question>. '+spec)+'<question>'
    g=e.gen(tag,[p],n,768)[0]
    valid=[]
    for i,a in enumerate(g):
        q,sep,rest=a['y'].partition('</question>')
        h=re.search(r'<hint>(.*?)</hint>',rest,re.S)
        if not sep or not q.strip() or (hints and not (h and h[1].strip())):continue
        valid.append((i,q.strip(),h[1].strip() if hints else ''))
    f.serve()
    return p,g,valid

def crux_literal(x):
    if type(x) is dict:
        return 'dict:'+repr(sorted((crux_literal(k),crux_literal(v)) for k,v in x.items()))
    if type(x) in (tuple,list):
        return type(x).__name__+':'+repr([crux_literal(v) for v in x])
    if type(x) is set:
        return 'set:'+repr(sorted(crux_literal(v) for v in x))
    return type(x).__name__+':'+repr(x)

def cp_answer(b,row):
    if b!='crux':
        return response(b,row['y'])
    matches=re.findall(r'<answer>(.*?)</answer>',row['y'],re.S)
    if row['stop']=='length' or len(matches)!=1 or len(matches[0])>1024:
        return ''
    try:
        return crux_literal(ast.literal_eval(matches[0].strip()))
    except (ValueError,SyntaxError,TypeError,RecursionError):
        return ''

def vote(b,answers):
    vals=[cp_answer(b,a) for a in answers]
    votes=Counter(x for x in vals if x)
    winner,n=votes.most_common(1)[0] if votes else ('',0)
    return winner,n,[int(x==winner) if x else -1 for x in vals]

def cp(e,f,b,st,limit):
    # Self-generated fixed pseudo-label probe, held apart from training.
    if not st.get('probe'):
        _,_,questions=generate(e,f,b,'probe-init',24)
        ps=[solve_prompt(e,b,q) for _,q,_ in questions]
        ps=ps[:e.left]
        e.left-=len(ps)
        answers=e.gen('probe-labels',ps,8,CAP[b]) if ps else []
        st['probe']=[]
        for p,g in zip(ps,answers):
            v,n,_=vote(b,g)
            if n>=2:st['probe'].append((p,v))
        if not st['probe']:return [],dict(results=[])
        st['probe']=list(map(list,st['probe'][:16]))
    def score():
        ps=[x[0] for x in st['probe']]
        if len(ps)>e.left:
            if e.left:e.gen('cp-check',ps[:e.left],1,CAP[b],True)
            e.left=0
            return st.get('previous',0.)
        e.left-=len(ps)
        outs=e.gen('cp-check',ps,1,CAP[b],True)
        return sum(cp_answer(b,a[0])==v for (_,v),a in zip(st['probe'],outs))/len(ps)
    if 'previous' not in st:st['previous']=score()
    if not e.left:return [],dict(results=[])
    p,g,valid=generate(e,f,b,'generate',32)
    if b=='crux':
        seen=set()
        unique=[]
        for item in valid:
            question=' '.join(item[1].split())
            if question not in seen:
                unique.append(item)
                seen.add(question)
        valid=unique
    valid=[x for x in valid if all(solve_prompt(e,b,x[1])!=z[0] for z in st['probe'])][:min(limit,e.left)]
    e.left-=len(valid)
    ps=[solve_prompt(e,b,x[1]) for x in valid]
    gs=e.gen('solver',ps,8,CAP[b]) if ps else []
    rows=[];results=[]
    for (_,q,_),pr,a in zip(valid,ps,gs):
        v,h,rs=vote(b,a)
        results.append(dict(q=q,vote=v,h=h,parsed=sum(x!=-1 for x in rs),
                            distinct=len({cp_answer(b,z) for z in a}-{''}),
                            raw_distinct=len({z['y'] for z in a})))
        rows+=group(pr,a,rs)
    update=f.train('solver',rows)
    f.serve()
    now=score() if update['live'] else st['previous']
    gain=100*(now-st['previous'])
    # One scalar return for the entire batch. Centering here would remove it.
    coach=group(p,[g[i] for i,_,_ in valid],[gain]*len(valid),'proposer',raw=True)
    train=f.train('proposer',coach)
    st['previous']=now
    return rows,dict(results=results,probe_score=now,coach_reward=gain,challenger=train,solver_update=update)

def quality(q,c,r):
    if not (100<=len(c)<=10000 and len(c)<=2.5*len(r)):return False
    if len(c)>=500 and len(zlib.compress(c.encode(),1))/len(c.encode())<.15:return False
    if len(os.path.commonprefix([c.lstrip(),q.lstrip()]))>=30:return False
    return not c.lstrip().startswith(('Assistant:','AI:','Bot:','User:','Human:'))

def dpo(f,rows):
    # Mean per-token log probabilities as in g_zero/phase3.py. A frozen
    # pre-update adapter is the reference for all four optimizer steps.
    import torch
    from rsi.policy.learner import TrainSample
    f.select('solver')
    f.model.eval()
    pairs=[r for r in rows if r['adv']]
    stats=dict(grad=0.,live=len(pairs),batches=0,kl=0.,norms=[])
    if not pairs:return stats
    samples=[TrainSample(f.tokenizer.encode(r['prompt'],add_special_tokens=False),r['ids'],1.,1.) for r in pairs]
    def logps(batch):
        lp,mask=f._forward(batch)
        return (lp*mask).sum(1)/mask.sum(1)
    @torch.no_grad()
    def means(xs):
        out={}
        for batch in f.batches(xs):out.update(zip(map(id,batch),logps(batch).tolist()))
        return torch.tensor([out[id(x)] for x in xs]).view(-1,2)
    ref=means(samples)
    for part in range(4):
        xs=[s for i,s in enumerate(samples) if i//2%4==part]
        if not xs:continue
        ratios=means(xs)-ref[part::4]
        # d(-log sigmoid(2*margin))/d log-p, recomputed per microbatch.
        w=2*torch.sigmoid(-2*(ratios[:,0]-ratios[:,1]))/len(ratios)
        weights=dict(zip(map(id,xs),torch.stack([-w,w],dim=1).flatten().tolist()))
        f.opt.zero_grad(set_to_none=True)
        f.model.train()
        for batch in f.batches(xs):
            lp=logps(batch)
            (lp*lp.new_tensor([weights[id(s)] for s in batch])).sum().backward()
            stats['batches']+=1
        norm=torch.nn.utils.clip_grad_norm_(list(f.params.values()),1.,error_if_nonfinite=True).item()
        if norm>0:f.opt.step();f.steps['solver']+=1
        f.opt.zero_grad(set_to_none=True)
        f.model.eval()
        stats['grad']=max(stats['grad'],norm)
        stats['norms'].append(dict(solver=norm))
    return stats

def gzero(e,f,b,st,limit):
    def sample(tag,n,count):
        p,g,valid=generate(e,f,b,tag,n,True)
        ps=[solve_prompt(e,b,q) for _,q,_ in valid]
        hs=[solve_prompt(e,b,q,h) for _,q,h in valid]
        hard=e.gen(tag+'-hard',ps,count,CAP[b]) if ps else []
        pairs=[];idx=[]
        for i,ans in enumerate(hard):
            for j,a in enumerate(ans):
                if a['y'].strip():
                    pairs.extend([(ps[i],a['y']),(hs[i],a['y'])]);idx.append((i,j))
        lp=f.probe_logp(pairs) if pairs else []
        ds=dict(zip(idx,[x-y for x,y in zip(lp[::2],lp[1::2])]))
        return p,g,valid,ps,hs,hard,ds
    p,g,valid,_,_,_,ds=sample('generate',8,1)
    qs=['__INVALID__']*len(g);scores=[-1.]*len(g)
    for i,(k,q,h) in enumerate(valid):
        qs[k]=q
        if (i,0) in ds:scores[k]=ds[i,0]-.03*max(0,len(h)-200)/100
    scores=[x-y for x,y in zip(scores,cluster_share(qs))]
    avg=statistics.mean(scores)
    prop=f.train('proposer',group(p,g,[s-avg for s in scores],'proposer',raw=True))
    _,_,v,ps,hs,hard,ds=sample('regenerate',32,4)
    assisted=e.gen('solver',hs,4,CAP[b]) if hs else []
    cut=statistics.median(ds.values()) if ds else None
    rows=[];results=[]
    for i,(_,q,h) in enumerate(v):
        keep=[];answers=[]
        for j,(a,c) in enumerate(zip(hard[i],assisted[i])):
            ok=(i,j) in ds and ds[i,j]<=cut and quality(q,c['y'],a['y']) and a['ids']!=c['ids']
            keep.append(int(ok));answers.extend([c,a])
        if not sum(keep):continue
        rows+=group(ps[i],answers,[u for x in keep for u in (x,-x)],raw=True)
        results.append(dict(q=q,hint=h,accepted_pairs=sum(keep),delta=[ds.get((i,j)) for j in range(4)]))
        if len(results)>=limit:break
    return rows,dict(results=results,challenger=prop,cut=cut,proposal_scores=scores,solver_update=dpo(f,rows))
