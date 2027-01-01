"""AZR adapters for three domains. The proposer owns all data, inputs and transformations."""
import ast,random,re,sys
from collections import Counter
from domains import check,unpack,decode,task,solve,join,forward,correct,literal,block,run_code
from cold import SPEC,az_prompt
from play import pretty
from runtime import CAP,OUT,save
from step import group,normalize

ROLES=('deduction','abduction','induction')
FAMILIES={'omega6':('gcd','factors','det','rank','linear','polygon'),
          'erdos':('triangles','diameter','components'),'crux':('python',)}
SLOTS=dict(gcd='b',factors='n',det='m',rank='m',linear='b',polygon='colors',
           triangles='node',diameter='edges',components='edges',python='x')
FIELDS={'gcd':'a b','factors':'n','det':'m','rank':'m','linear':'m b','polygon':'colors shift'}
def family(b,x):
    return 'python' if b=='crux' else x['query' if b=='erdos' else 'kind']

def schema(b,f):
    if b=='crux':
        return ('Write a deterministic, pure Python function def f(x) with a single argument. No imports, external state or I/O. '
                'Use multiple transformations requiring state tracking. Avoid lookup tables and hardcoding individual cases. '
                'Give one matching argument x as an actual JSON value. Return only a JSON object with exactly two fields: code and x. Escape line breaks in code as literal backslash-n.')
    if b=='erdos':
        return ('Give only a JSON simple undirected graph with integer n, vertices 0 through n-1, distinct edges as pairs '
                'of vertex indices in "edges", and "query" equal to "'+f+'". '+
                dict(triangles='Include the integer "node" for counting triangles through this vertex.',
                     diameter='Use a connected graph. Compute diameter.',components='Count connected components.')[f])
    return SPEC[b]+' Use only kind "'+f+'" and the fields '+FIELDS[f]+'.'

def propose(e,b,k,f,refs=(),seed=None):
    if b=='crux' and k!='induction':
        from crux32 import request
        return request(e,k,refs)
    if k=='induction':
        if b=='crux':
            text=('Invent 10 distinct inputs producing diverse outputs for the same template. '
                  'Write a message helping someone infer the transformation without disclosing the code, template or answers. '
                  'Return only JSON with keys "inputs" (list of actual values) and "message" (string).\n'
                  'Each input is one JSON argument to this Python function.\n'+pretty(seed['p']))
        else:
            spec={'gcd':'a positive integer operand','factors':'an integer with at least two distinct prime factors',
                  'det':'an integer square matrix','rank':'a rectangular integer matrix',
                  'linear':'an integer vector for which the system has an integral solution',
                  'polygon':'a string of colors R and B','triangles':'a single vertex index from 0 through n-1',
                  'components':'a complete list of undirected edges, each edge a pair of vertex indices',
                  'diameter':'a complete edge list of a connected graph on all n vertices'}[f]
            text=('Template for '+f+': '+pretty(seed['p'])+'\n'
                  'Invent 2 to 6 distinct values that can replace "$", preferably producing different outputs. '
                  'Each value is '+spec+'. Write a short message explaining the computation without disclosing '
                  'the template or the answers. Return only a JSON object with keys "inputs" and "message". '
                  'The inputs list must contain the raw replacements. Do not wrap them in objects or stringify numbers or lists.')
    else:
        aim='infer '+SLOTS[f]+' given the result' if k=='abduction' else 'infer the result'
        text=('Design an original, nontrivial problem to '+aim+'. '+schema(b,f)+
              ' Return the full instance, without its solution. Choose a different computational structure from the references.')
        if refs:text+='\nPrior model-generated references:\n'+'\n'.join(pretty(t['x']) for t in refs)
    return e.chat(text)

def shape(b,x,f):
    check(family(b,x)==f)
    if b=='crux':
        check(set(x)=={'x','code'})
        defs=[a for a in ast.parse(x['code']).body if isinstance(a,ast.FunctionDef) and a.name=='f']
        check(len(defs)==1 and len(defs[0].args.args)==1)
    elif b=='omega6':
        check(set(x)=={'kind',*FIELDS[f].split()})
    else:
        check(set(x)==({'query','edges','n','node'} if f=='triangles' else {'query','edges','n'}))

def slot_value(f,v):
    # Accept unambiguous serializations of the same value. Never synthesize data.
    if type(v)==dict and set(v)=={SLOTS[f]}:v=v[SLOTS[f]]
    if isinstance(v,str) and f!='polygon':
        v=unpack(v)
    return v

def validate(b,f,a,rng,seed=None):
    try:
        check(a['stop']!='length')
        if b=='crux' and not seed:
            from crux32 import parse
            obj=parse(a['y'])
        else:obj=unpack(a['y']) if seed else decode(b,a['y'])
        check(type(obj)==dict)
    except Exception:return None,-1.
    try:
        if not seed:
            shape(b,obj,f)
            check(len(pretty(obj))<=1800)
            t=task(b,obj)
            return t,None
        check(type(obj['inputs'])==list and isinstance(obj['message'],str) and obj['message'].strip())
        msg=obj['message'][:500]
        check(pretty(seed['p']) not in msg and (b!='crux' or 'def f(' not in msg))
        pairs={}
        for value in obj['inputs'][:10]:
            try:
                i=literal(repr(value)) if b=='crux' else slot_value(f,value)
                pairs[pretty(i)]=[i,solve(b,join(b,seed['p'],i))]
            except Exception:continue
        pairs=list(pairs.values())
        check(len(pairs)>=2)
        rng.shuffle(pairs)
        public=len(pairs)//2
        check(len(pretty(pairs[:public]))<=2100)
        return dict(p=seed['p'],pairs=pairs,public=public,msg=msg),None
    except Exception:return None,-.5

def ask(e,b,k,t):
    if b=='omega6':
        from contracts import omega,inverse
        if k=='deduction':return e.chat(omega(t['x']))
        if k=='abduction':return e.chat(inverse(t))
    if k=='deduction':return e.chat(forward(b,t['x']))
    if k=='abduction':
        if b=='crux':
            body='Find any single Python literal x such that f(x) returns the target. Return the literal, not a program.\n'+t['p']
        else:
            f=family(b,t['p'])
            name=SLOTS[f]
            body=('Find one valid value of '+name+' replacing "$" to produce the target. '+schema(b,f)+
                  '\nTemplate: '+pretty(t['p'])+'\nReturn only the missing value as JSON, without a field name.')
            if f=='triangles':body+=' The requested value is a vertex index, not the number of triangles.'
        body+='\nTarget: '+str(t['y'])
    else:
        body=('Infer a Python function def f(x) implementing the examples. Return the full function in a python code block. '
              'One input and output per pair, each shown as a Python literal string.' if b=='crux' else
              'Infer a template matching the examples. '+SPEC[b]+
              ' Replace exactly one varying field by "$". Return the template JSON. Each pair is [value for "$", result].')
        body+='\nDescription: '+t['msg']+'\nExamples: '+pretty(t['pairs'][:t['public']])
    return e.chat(body+'\nGive the final answer inside <answer>...</answer>.')

def typed(v):
    if type(v)==dict:return dict,frozenset((typed(k),typed(x)) for k,x in v.items())
    if type(v) in (list,tuple):return type(v),tuple(map(typed,v))
    if type(v) in (set,frozenset):return type(v),frozenset(map(typed,v))
    return type(v),v

def same(b,a,c):
    return typed(ast.literal_eval(a))==typed(ast.literal_eval(c)) if b=='crux' else a==c

def reward(b,k,t,a):
    s=a['y']
    if a['stop']=='length':return -1.
    if b=='omega6' and k=='deduction':
        boxes=re.findall(r'\\boxed\{\s*([+-]?\d[\d,]*)\s*\}',s)
        if not boxes:return -1.
        return 1. if int(boxes[-1].replace(',',''))==t['y'] else -.5
    ans=re.findall(r'<answer>(.*?)</answer>',s,re.S)
    if len(ans)!=1 or not ans[0].strip():return -1.
    value=ans[0].strip()
    try:
        if b=='crux' and value.startswith('```python'):value=block(value,'python').strip()
        elif b=='crux':value=value.strip('`').strip()
        if k=='deduction':
            ok=same(b,literal(value),t['y']) if b=='crux' else correct(b,t,s)
        elif k=='abduction':
            i=literal(value) if b=='crux' else unpack(value)
            ok=same(b,solve(b,join(b,t['p'],i)),t['y'])
        elif b=='crux':
            ys=run_code(value,[i for i,_ in t['pairs']])
            ok=len(ys)==len(t['pairs']) and all(same(b,y,target) for y,(_,target) in zip(ys,t['pairs']))
        else:
            p=unpack(value)
            f=family(b,p)
            check(p[SLOTS[f]]=='$' or (f=='gcd' and p.get('a')=='$'))
            shape(b,p,f)
            ok=all(solve(b,join(b,p,i))==y for i,y in t['pairs'])
    except Exception:ok=False
    return 1. if ok else -.5

def initialize(e,b,m):
    assert m=='azr'
    rng=random.Random(17)
    pools={k:{f:[] for f in FAMILIES[b]} for k in ROLES}
    for j in range(8):
        todo=[f for f in FAMILIES[b] if len(pools['deduction'][f])<6]
        if not todo:break
        ps=[az_prompt(e,b) if b=='crux' and j%2==0 else propose(e,b,ROLES[j%2],f) for f in todo]
        for f,rows in zip(todo,e.gen('init-azr'+str(j),ps,12,768)):
            save(OUT/f'cold-{j}-{f}.json',[a['y'] for a in rows])
            for a in rows:
                t,_=validate(b,f,a,rng)
                if t and t not in pools['deduction'][f]:
                    for k in ROLES[:2]:pools[k][f].append(t)
    print('SEEDS',{f:len(v) for f,v in pools['deduction'].items()},flush=True)
    check(any(pools['deduction'].values()))
    save(OUT/'model-seeds.json',pools['deduction'])
    return dict(step=0,revision=2,pools=pools)

def azr(e,b,state,limit):
    assert state['revision']==2
    pools=state['pools']
    rng=random.Random(17+state['step'])
    jobs=[]
    fam=FAMILIES[b]
    for k in ROLES:
        for i in range(8):
            f=fam[(state['step']*8+i)%len(fam)]
            if k=='induction':
                bank=pools[rng.choice(ROLES[:2])][f] or pools['deduction'][f] or pools['abduction'][f]
                if not bank:continue
                t=rng.choice(bank)
                jobs.append((k,f,propose(e,b,k,f,seed=t),t))
            else:
                hist=pools[k][f]
                refs=[t for t in rng.sample(hist,min(6,len(hist))) if len(pretty(t['x']))<760]
                jobs.append((k,f,propose(e,b,k,f,refs),None))
    ps=[p for k,f,p,t in jobs]
    props=e.gen('az-propose',ps,1,768)
    scores,todo,add,valid,replay={ },[],[],Counter(),Counter()
    examples={}
    for j,((k,f,p,seed),(a,)) in enumerate(zip(jobs,props)):
        t,bad=validate(b,f,a,rng,seed)
        examples.setdefault('proposer-'+k,dict(family=f,text=a['y'],valid=bool(t)))
        if t:
            add.append((k,f,t))
            valid[k]+=1
            todo.append((j,k,f,t))
        else:
            scores[j]=bad
            hist=pools[k][f]
            if hist:todo.append((None,k,f,rng.choice(hist)))
    rng.shuffle(todo)
    todo=todo[:limit]
    ps=[ask(e,b,k,t) for j,k,f,t in todo]
    gs=e.gen('az-solve',ps,8,CAP[b]) if ps else []
    learner,results,signals=[],[],{}
    for (j,k,f,t),p,g in zip(todo,ps,gs):
        rs=[reward(b,k,t,a) for a in g]
        h=rs.count(1.)
        if j is None:replay[k]+=1
        else:scores[j]=1-h/8 if h else 0.
        learner+=group(p,g,rs,'solver-'+k,raw=True)
        results.append(dict(kind=k,family=f,h=h,t=t,replayed=j is None,malformed=rs.count(-1.)))
        examples.setdefault('solver-'+k,dict(family=f,problem=t,text=g[0]['y'],reward=rs[0]))
    for j,v in scores.items():
        learner+=group(jobs[j][2],props[j],[v],'proposer-'+jobs[j][0],raw=True)
    for role in sorted(set(s['role'] for s in learner)):
        rows=[s for s in learner if s['role']==role]
        vals=[s['adv'] for s in rows]
        signals[role]=dict(n=len(rows),positive=sum(v>0 for v in vals),variation=len(set(vals))>1)
        for s,u in zip(rows,normalize(vals)):s['adv']=u
    for k,f,t in add:
        pool=pools[k][f]
        pool.append(t)
        if len(pool)>16384:del pool[:-16384]
    print('AZR_ROLES',dict(valid),dict(replay),signals,flush=True)
    return learner,dict(valid=dict(valid),replay=dict(replay),results=results,proposal_scores=list(scores.values()),signals=signals,examples=examples)

if __name__=='__main__':
    import online
    b=sys.argv[1]
    assert b in FAMILIES and OUT.name=='gb22-azr-'+b+'-v2-s17'
    online.initialize,online.azr=initialize,azr
    online.main('azr',b)
