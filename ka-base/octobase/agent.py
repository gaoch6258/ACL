from runtime import fmt
"""Agent0-GT. No demonstrations, seed pool, task mutations or test loader."""
import ast, json, re, subprocess, sys, math, statistics
from collections import Counter
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from runtime import CAP
from cold import schema
from domains import task,decode,forward
from repetition import shares
G=8
def tool(src):
    try:
        p=subprocess.run([sys.executable,'-IS',str(Path(__file__).with_name('python_tool.py'))],
                         input=src,text=True,capture_output=True,timeout=3,env={},cwd='/tmp')
        if not p.returncode:return json.loads(p.stdout),True
    except (ValueError,OSError,subprocess.TimeoutExpired):pass
    return 'Execution error. Use only builtins or math and print the result.',False

def key(v):
    if isinstance(v,dict):return ('dict',frozenset((key(k),key(a)) for k,a in v.items()))
    if isinstance(v,(list,tuple)):return (type(v).__name__,tuple(map(key,v)))
    if isinstance(v,(set,frozenset)):return ('set',frozenset(map(key,v)))
    return (type(v).__name__,v)

def parse(b,text):
    try:
        s=text.strip()
        hits=re.findall(r'<answer>(.*?)</answer>',s,re.S)
        if hits:s=hits[-1].strip()
        elif '<answer>' in s:return None
        elif 'Final:' in s:s=s.rsplit('Final:',1)[1].strip()
        s=s.split('</answer>')[0].strip()
        if b=='knights':
            s=re.sub(r'[\s,]+','',s.upper())
            return s if re.fullmatch('[KN]{2,10}',s) else None
        if b=='crux':return key(ast.literal_eval(s))
        return int(s) if re.fullmatch(r'[-+]?\d+',s) else None
    except (ValueError,TypeError,OverflowError,SyntaxError,RecursionError):return None

def question(b,t):
    if b=='knights':
        return ('Knights tell the truth, knaves lie. Each letter is true iff that person is a knight. Statements: '
                +json.dumps(t['x'])+'. Find all identities in speaker order as a string of K (knight) or N (knave).')
    if b=='crux':return 'Predict the return value as one Python literal.\n'+t['x']['code']+'\nCall: f('+t['x']['x']+')'
    return forward(b,t['x']).split(' Give the integer')[0].split(' Present the answer in LaTeX')[0]

FIRST={'knights':'{"A":','crux':'{"code":','omega6':'{"kind":','erdos':'{"n":'}
def propose(e,b,tag,count,n,declare):
    p=('Design a challenging, original problem for a solver with access to Python. It must have a unique verifiable result.\n'
       +schema(b)+'\nReturn just the JSON instance inside <question>...</question>.'
       +('\nDetermine its correct answer as well.' if declare else '')+'\n<question>'+FIRST[b])
    if b=='knights':
        p=(schema(b)+'\nUse two to five consecutive speakers. Write compact Boolean statements.\n'
           'Syntax: <question>{"A":"B","B":"not A or B","C":"A != B"}</question>\n'
           'Generate a different puzzle. Output only a JSON object, then close the tag.\n<question>'+FIRST[b])
    group=e.gen(tag,[p]*count,n,768)
    data=[]
    for samples in group:
        for a in samples:
            row=dict(turns=[(p,a)],t=None,claim=None,raw=a['y'])
            try:
                s=FIRST[b]+a['y'].split('</question>')[0].strip()
                if '<|' in s or len(s)>8000:raise ValueError()
                _,end=json.JSONDecoder().raw_decode(s)
                if b=='knights':
                    if a['stop']=='length':raise ValueError()
                    s=s[:end]
                elif s[end:].strip():raise ValueError()
                x=decode(b,s)
                if b=='crux':
                    z=ast.parse(x['code'])
                    if not any(isinstance(f,ast.FunctionDef) and f.name=='f' and len(f.args.args)==1 for f in z.body):raise ValueError()
                t=task(b,x)
                if b=='crux':key(ast.literal_eval(t['y']))
                if b=='knights' and x=={'A':'B','B':'not A or B','C':'A != B'}:raise ValueError()
                q=question(b,t)
                if len(e.tok.encode(q,add_special_tokens=False))>1400:raise ValueError()
                row.update(t=t,q=q)
            except (ValueError,TypeError,KeyError,IndexError,AssertionError,SyntaxError,AttributeError,RecursionError,OverflowError,TimeoutError,ZeroDivisionError):pass
            data.append(row)
    ok=[r for r in data if r['t']]
    if declare and ok:
        ps=[p+r['raw']+'\n'+r['q']+'\nReturn just the final answer inside the tags.\n<answer>' for r in ok]
        for r,prompt,(a,) in zip(ok,ps,e.gen('claim',ps,1,160),strict=True):
            r['turns'].append((prompt,a))
            r['claim']=parse(b,a['y'])
    return data

def act(e,b,qs,tag,n,tools=True,greedy=False):
    # Each segment uses the exact prompt used at sampling time. Observations are never supervised.
    inst=('Use Python when helpful. To run code, output a fenced block starting with \x60\x60\x60python and ending with \x60\x60\x60. '
          'Each call starts fresh. Use print, Python builtins and math only. You will receive the output. '
          'Finish with <answer>value</answer>.' if tools else 'Give just the final answer in the tags.')
    start=[inst+'\nProblem: '+q+('\nSolution:\n' if tools else '\n<answer>') for q in qs]
    tracks=[dict(p=p,turns=[],calls=0,ok=0,v=None,left=CAP[b]) for p in start for _ in range(n)]
    active=tracks
    for turn in range(4 if tools else 1):
        if not active:break
        ts=[]; caps=[]
        for tr in active:
            available=min(tr['left'],6144-len(e.tok.encode(fmt(tr['p']),add_special_tokens=False)))
            if available>=16:
                k=min(CAP[b],available if turn==0 else 2**int(math.log2(available)))
                ts.append(tr);caps.append(k)
        calls=[]
        if ts:
            results=e.gen(tag+'-'+str(turn),[x['p'] for x in ts],1,caps,greedy)
            for r,a in zip(ts,(z for g in results for z in g),strict=True):
                r['turns'].append((r['p'],a));r['left']-=len(a['ids'])
                text=a['y']
                code=re.search(r'\x60\x60\x60python\s*\n(.*?)\x60\x60\x60',text,re.S)
                if tools and code and turn<3 and r['left']>=16:
                    calls.append((r,code[1]));continue
                r['v']=parse(b,text)
        active=[]
        if calls:
            with ThreadPoolExecutor(3) as pool:
                for (r,c),(msg,ok) in zip(calls,pool.map(tool,[c for _,c in calls])):
                    r['calls']+=1;r['ok']+=int(ok)
                    text=r['turns'][-1][1]['y'].removesuffix('\n```output')
                    r['p']+=text+('' if text.endswith('\n') else '\n')+'```output\n'+msg[:500]+'\n\x60\x60\x60\n'+('Final answer:\n' if turn==2 else '')
                    active.append(r)
    return [tracks[i:i+n] for i in range(0,len(tracks),n)]

def vote(g,curation=False):
    c=Counter(r['v'] for r in g if r['v'] is not None)
    if not c:return None,0.
    ans,h=c.most_common(1)[0]
    return ans,h/(sum(c.values()) if curation else len(g))

def group(g,rewards,role,score,idx):
    mean=statistics.mean(rewards);std=statistics.stdev(rewards)
    trust=max(0.,min(1.,(score-.3)/.5)) if role=='solver' else 1.
    for r,v in zip(g,rewards,strict=True):
        a=(v-mean)/(std+1e-6)*(.6+.4*trust)
        total=max(1,sum(len(t['ids']) for _,t in r['turns']))
        for prompt,t in r['turns']:
            yield dict(prompt=prompt,ids=t['ids'],adv=a,portion=len(t['ids'])/total,
                       hi=1.2+.1*(1-trust),role=role,group=idx)

def run(e,f,b,limit,trial,left=30000):
    f.serve('proposer')
    batch=propose(e,b,'curriculum',2 if trial else 4,4,True)
    valid=[r for r in batch if r['t'] and r['claim'] is not None]
    # Skip whole unscored proposer groups at the final boundary.
    from ka01 import allow
    mix={}
    skip={id(x) for x in valid[left:]}
    skip.update(id(x) for x in valid[:left] if not allow(mix,'judge',x['t']))
    valid=[x for x in valid[:left] if id(x) not in skip]
    left-=len(valid)
    reps=shares([r.get('q','invalid') for r in batch])
    for i,r in enumerate(batch):r.update(reward=-1.,penalty=reps[i],calls=0,ok=0)
    f.serve()
    for r,g in zip(valid,act(e,b,[r['q'] for r in valid],'judge',5),strict=True):
        a,s=vote(g)
        agreed=s>.1 and a==r['claim']
        calls=sum(x['calls'] for x in g)
        r.update(score=s,agree=agreed,calls=calls,ok=sum(x['ok'] for x in g),
                 reward=(min(s,1-s) if agreed else 0.)+.05*calls/len(g)-r['penalty'])
    p_rows=[]
    for j in range(0,len(batch),4):
        part=batch[j:j+4]
        part=[x for x in part if id(x) not in skip]
        if len(part)<2:continue
        p_rows.extend(group(part,[r['reward'] for r in part],'proposer',1.,j//4))
    pstat=f.train('proposer',p_rows)
    f.serve('proposer')
    pool=propose(e,b,'pool',4 if trial else (16 if b=='knights' else 8),4,False)
    candidates=[r for r in pool if r['t']]
    f.serve()
    candidates=[r for r in candidates[:left] if allow(mix,'vote',r['t'])]
    limit=min(limit,left-len(candidates))
    curated=[];scores=[]
    for r,g in zip(candidates,act(e,b,[r['q'] for r in candidates],'vote',9,False),strict=True):
        mode,s=vote(g,True);scores.append(s)
        if .3<=s<=.8 and len(curated)<limit:
            r.update(mode=mode,score=s);curated.append(r)
    rows=[]; results=[]
    curated=[r for r in curated if allow(mix,'solver',r['t'])]
    fresh=act(e,b,[r['q'] for r in curated],'execute',G)
    for j,(r,g) in enumerate(zip(curated,fresh,strict=True)):
        gt=r['t']['y']
        if b=='crux':gt=key(ast.literal_eval(gt))
        rewards=[int(x['v']==gt) for x in g]
        rows.extend(group(g,rewards,'solver',r['score'],j))
        results.append(dict(q=r['q'],gt=r['t']['y'],vote_matches=gt==r['mode'],score=r['score'],h=sum(rewards),
                            calls=sum(x['calls'] for x in g),ok=sum(x['ok'] for x in g),
                            actions=[[a['y'] for _,a in x['turns']] for x in g]))
    stat=f.train('solver',rows)
    prop=[{k:r[k] for k in ('raw','calls','ok','reward','penalty','score','agree') if k in r} for r in batch]
    return dict(ka01=mix,proposals=prop,valid=len(valid),pool_valid=len(candidates),pool_scores=scores,
                results=results,proposer=pstat,solver=stat)
