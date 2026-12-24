"""Build isolated updates to RSI's pinned P0 or GZ2 release, leave real runs intact."""
from pathlib import Path
import json,hashlib,shutil,sys
here=Path(__file__).resolve().parent
src,d,gz=map(Path,sys.argv[1:4])
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for n,h in json.loads((src/'sha.json').read_bytes()).items():assert sha(src/n)==h,n
shutil.copytree(src,d,ignore=shutil.ignore_patterns('__pycache__'))
def edit(file,a,b):
    p=d/(file+'.py');s=p.read_text()
    if s.count(a)!=1:raise ValueError((file,a[:100],s.count(a)))
    p.write_text(s.replace(a,b))
def block(f,a,b,body):
    s=(d/(f+'.py')).read_text()
    edit(f,s[s.index(a):s.index(b,s.index(a))],body)
def pre(f,a,b):
    edit(f,a,b+a)
def between(s,a,b):
    return s[s.index(a):s.index(b,s.index(a))]
isgz=(src/'gz_policy.py').exists()
if not isgz:
    run=(gz/'runtime.py').read_text()
    block('runtime','        outs=self.llm.generate','        print(\'GENERATED',between(run,'        sched=self.llm','        print(\'GENERATED'))
    run=(gz/'online.py').read_text()
    pre('online','        items=[]',between(run,'        proof=e.meter','        items=[]'))
    edit('ppo',"revision='P0'","revision='P1',reward_samples=8,solver_rollouts=1")
    edit('lora_online',"i//8 if role == 'solver' else i","i")
    edit('lora_online',"    assert counters['solver'] % 8 == 0","    # independent single solver sample per task")
    edit('online','assert len(solver)==8*n','assert len(solver)==n')
    edit('online','solver_samples=len(solver)','solver_samples=n,estimate_samples=8*sum(detail["valid"].values())')
    edit('online','from accept import accept','from gate_p1 import accept')
    edit('online',"if st['step']>=8:","if st['step']>=12:")
    edit('online',"if accept(b,OUT,st,rows):","if accept(b,OUT,st,rows,e,f):")
    edit('online',"interval=1000 if LORA and b=='omega6' else 1024","interval=1024")
    edit('runtime',"stop=['</answer>'] if prompts[i].endswith(",'''stop=['</answer>'] if (prompts[i].endswith('{"kind":"') or prompts[i].endswith(''')
    edit('runtime',')) else None,','))) else None,')
    az='azr_domains_v2'
    pre(az,'def propose(','''def display(t):
    # Exactly one decode of our own internal representation, including strings.
    raw=t['x']
    obj=dict(raw,x=ast.literal_eval(raw['x']))
    shown=pretty(obj)
    check(decode('crux',shown)==raw)
    return shown

def eligible(t):
    try:return len(display(t))<760
    except (ValueError,TypeError,SyntaxError,OverflowError):return False

def learnability(h):
    assert 0<=h<=8
    return 1-h/8 if 0<h<8 else -.5

def omega_prefix():
    return '<answer>{"kind":"'

''')
    edit(az,"pretty(t['x']) for t in refs","(display(t) if b=='crux' else pretty(t['x'])) for t in refs")
    edit(az,"if len(pretty(t['x']))<760","if (eligible(t) if b=='crux' else len(pretty(t['x']))<760)")
    edit(az,'Give one matching argument x as an actual JSON value.', 'Give x as an actual JSON value matching the parameter type and reaching the main computation. Use raw arrays and objects, never their quoted representations. Do not return an error sentinel for this input.')
    pre(az,'    if k==\'deduction\':return e.chat(forward',r'''        if k=='induction':
            body=('Infer the hidden mathematical function. Return its JSON template, not a numeric result. '
                  'Exactly one varying field must be the string "$". Keep the other fields constant. '
                  'The pairs show [replacement, result]. Your template must work on new inputs. '
                  'Available schemas: '+SPEC[b]+' Valid template shapes include '
                  '{"kind":"rank","m":"$"}, {"kind":"factors","n":"$"}, {"kind":"det","m":"$"}. '
                  'Choose the kind from the description and examples. Do not copy an example blindly. '
                  'For gcd vary b, for linear vary b, and for polygon vary colors. '
                  'Finish with }</answer> only.\nDescription: '+t['msg']+'\nPairs: '+pretty(t['pairs'][:t['public']]))
            return e.chat(body)+omega_prefix()
''')
    pre(az,"    if a['stop']=='length':return -1.",'''    if b=='omega6' and k=='induction':s=omega_prefix()+s
''')
    edit(az,'    except Exception:ok=False','    except Exception:return -1.')
    edit(az,"        rng.shuffle(pairs)","        check(len(pairs)==len(obj['inputs']))\n        rng.shuffle(pairs)")
    block(az,"    gs=e.gen('az-solve'","    for j,v in scores.items():",'''    fresh=[i for i,z in enumerate(todo) if z[0] is not None]
    probe=e.gen('az-estimate',[ps[i] for i in fresh],8,CAP[b]) if fresh else []
    estimates=dict(zip(fresh,probe))
    gs=e.gen('az-solve',ps,1,CAP[b]) if ps else []
    learner,results,signals=[],[],{}
    for idx,((j,k,f,t),p,g) in enumerate(zip(todo,ps,gs)):
        rs=[reward(b,k,t,a) for a in g]
        if j is None:
            replay[k]+=1
            h=0
        else:
            h=sum(reward(b,k,t,a)==1 for a in estimates[idx])
            scores[j]=learnability(h)
        learner+=group(p,g,rs,'solver-'+k,raw=True)
        results.append(dict(kind=k,family=f,h=h,estimated=j is not None,t=t,replayed=j is None,
                            train_hit=int(rs[0]==1),malformed=int(rs[0]==-1)))
        examples.setdefault('solver-'+k,dict(family=f,problem=t,text=g[0]['y'],reward=rs[0]))
''')
    edit('accept',"hits=sum(x['h'] for x in a)","hits=sum(x['train_hit'] for x in a),estimate_hits=sum(x['h'] for x in fresh)")
    shutil.copy(here/'gate_p1.py',d)
    edit('online',"        if st['dry']>=16:print",'''        if not smoke:
            from gate_p1 import watch
            watch(OUT,st)
        if st['dry']>=16:print''')
    if 'omega-structure' in sys.argv[4:]:
        # Only fix punctuation, field and family requested in the prompt.
        pre(az,'def propose(','''def start_object(f):
    return '<answer>{"kind":"'+f+'","'+FIELDS[f].split()[0]+'":'

def finish_object(f,a):
    y=a['y'].rstrip()
    if not y.endswith('</answer>'):return dict(a,y='')
    return dict(a,y=start_object(f)[8:]+y[:-9].strip())

''')
        pre(az,"    if b=='crux' and k!='induction':\\n        return e.chat".replace('\\n','\n'),'''    if b=='omega6' and k!='induction':
        return e.chat(text+'\\nContinue the JSON object. Supply all remaining values and fields. End immediately with }</answer>.')+start_object(f)
''')
        pre(az,'                t,_=validate(b,f,a,rng)',"                if b=='omega6':a=finish_object(f,a)\n")
        pre(az,'        t,bad=validate(b,f,a,rng,seed)',"        if b=='omega6' and k!='induction':a=finish_object(f,a)\n")
        edit('runtime',"if (prompts[i].endswith",'''if ('<answer>{"kind":"' in prompts[i][-45:] or prompts[i].endswith''')
        edit(az,"return e.chat(inverse(t))","return e.chat(inverse(t)+' Give the value directly, then </answer>.')+'<answer>'")
        pre(az,"    if b=='omega6' and k=='induction':s=",'''    if b=='omega6' and k=='abduction':s='<answer>'+s
''')
        edit('gate_p1','if not any(grad[','if not all(grad[')
else:
    exec((here/'build_gz.py').read_text())
for p in d.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')
(d/'sha.json').write_text(json.dumps({str(p.relative_to(d)):sha(p) for p in d.rglob('*.py')},sort_keys=True))

