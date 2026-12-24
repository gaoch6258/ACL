"""GZ2 structural checks, with independent post-update diagnostics."""
import ast,json,re,textwrap,zlib
EX={
'crux':"""Python output prediction. Define a deterministic function f with positional arguments and include one Call: f(...) with literal arguments. Use simple built-ins, no imports, recursion, markdown, print or I/O.
<question>
def f(xs):
    return [v + 1 for v in xs if v > 0][::-1]
Call: f([3,-1,2])
</question><hint>Track the surviving elements before reversing the transformed list.</hint>""",
'erdos':"""Create an undirected graph as JSON with nodes 1 to n, n from 4 to 18. List distinct edges between different nodes. Choose exactly one task: "components" (connected component count), "diameter" (only connected graphs), "triangles" (triangles containing a target). Use "target" for triangles only. Never copy any example.
<question>{"n":5,"edges":[[1,3],[3,2],[2,5],[4,5]],"task":"diameter"}</question><hint>Compare the longest shortest paths from potential endpoints.</hint>
<question>{"n":7,"edges":[[1,2],[2,4],[4,6],[5,7]],"task":"components"}</question><hint>Mark reachable vertices and remember to count isolated vertices.</hint>
<question>{"n":6,"edges":[[1,2],[2,3],[1,3],[3,4],[4,5],[5,6]],"task":"triangles","target":3}</question><hint>Check which pairs of neighbors are joined to each other.</hint>"""}
def prompt(b):
    return """Invent a new complete problem, following the example format. Use only the two tags. Change the structure and inputs. All facts and the task belong in the question. The hint must be one short English strategy sentence without digits, literals, solution, questions or new facts.\n"""+EX[b]+'\nUse precisely this layout, including the concrete inputs and the closing tags. Keep the hint brief.'
def check(ok,why):
    if not ok:raise ValueError(why)
def program(q):
    s=q.replace(chr(96)*3+'python','').replace(chr(96)*3,'').strip()
    s=re.sub(r'\n(?:Call\s*:\s*)?print\((f\(.*\))\)\s*$',r'\nCall: \1',s,flags=re.I)
    m=re.fullmatch(r'(.+?)\n\s*(?:(?:#\s*)?(?:(?:example|function)\s+)?(?:call|input|output|test)\s*:\s*|(?:result|ans|output)\s*=\s*)?(f\s*\(.*\))\s*',s,re.S|re.I)
    check(m,'missing_call')
    t=ast.parse(textwrap.dedent(m[1]).strip())
    check(len(t.body)==1 and isinstance(t.body[0],ast.FunctionDef),'not_function')
    fun=t.body[0];a=fun.args
    check(fun.name=='f' and not fun.decorator_list and not (a.kwarg or a.vararg or a.kwonlyargs or a.defaults or a.posonlyargs),'signature')
    call=ast.parse(m[2],mode='eval').body
    check(isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='f' and not call.keywords and 1<=len(call.args)==len(a.args),'arguments')
    check(any(isinstance(x,ast.Return) for x in ast.walk(fun)),'no_return')
    for x in ast.walk(fun):
        check(not isinstance(x,(ast.ClassDef,ast.Global,ast.Nonlocal,ast.Import,ast.ImportFrom,ast.AsyncFunctionDef,ast.Lambda,ast.While,ast.Yield,ast.YieldFrom)),'unsafe')
        if isinstance(x,ast.Name):check(not x.id.startswith('_') and x.id not in ('f','print','eval','exec','input','open','random'),'unsafe')
        if isinstance(x,ast.Attribute):check(not x.attr.startswith('_'),'unsafe')
    args=', '.join(repr(ast.literal_eval(x)) for x in call.args)
    code=ast.unparse(t)
    check(len(code)+len(args)<1850,'too_long')
    return code+'\nCall: f('+args+')',(code,args),'function'
def dist(adj,u):
    d={u:0};queue=[u]
    for x in queue:
        for y in adj[x]:
            if y not in d:d[y]=d[x]+1;queue.append(y)
    return d
def graph(q):
    def unique(kv):
        check(len(kv)==len(dict(kv)),'duplicate_key')
        return dict(kv)
    obj=json.loads(q.replace(chr(96)*3+'json','').replace(chr(96)*3,''),object_pairs_hook=unique)
    n=obj['n'];edges=obj['edges'];task=obj['task']
    check(type(n)==int and 4<=n<=18 and isinstance(edges,list),'schema')
    check(task in ('triangles','components','diameter'),'task')
    if task!='triangles' and obj.get('target') is None:obj.pop('target',None)
    target=obj.get('target')
    check(set(obj)=={'n','edges','task'}|({'target'} if task=='triangles' else set()),'unexpected_field')
    if task=='triangles':check(type(target)==int and 1<=target<=n,'target')
    adj={i:set() for i in range(1,n+1)}
    for u,v in edges:
        check(type(u)==type(v)==int and u in adj and v in adj and u!=v and u not in adj[v],'edge')
        adj[u].add(v);adj[v].add(u)
    if task=='diameter':check(len(dist(adj,1))==n,'disconnected')
    es=sorted((u,v) for u in adj for v in adj[u] if u<v)
    query={'triangles':f'How many triangles include node {target}?','components':'How many connected components does this graph have?','diameter':'What is the diameter of the graph?'}[task]
    return f'Undirected graph with nodes 1 through {n}. Edges: {es}.\n{query}',(adj,task,target),task
def canonical(b,q,h):
    check(14<=len(h)<=240 and re.search('[A-Za-z]',h) and not re.search(r'[\d?=<>\x60{}\[\]\\]|\b(?:answer is|result is|zero|two|three|four|five|six|seven|eight|nine|ten|true|false|none|given that|suppose|instead|input is|output is|what|how many|write a|target is|call:|question:|predict the|find the number|calculate the number)\b',h,re.I),'bad_hint')
    parse=program if b=='crux' else graph
    s,x,fam=parse(q)
    check(s not in [parse(example)[0] for example in re.findall(r'<question>(.*?)</question>',EX[b],re.S)],'copied_example')
    return s,x,fam
def ask(b,q,h=''):
    if b=='erdos':
        graph_text,query=q.rsplit('\n',1)
        strategy=('\nStrategy: '+h) if h else ''
        return (graph_text+strategy+'\n\nQuestion: '+query+
                '\n\nYour answer should be an integer. Give your final integer inside <answer>...</answer>. '
                'Keep any calculation brief and end with the closing tag.')
    if b=='crux':
        return 'Predict the exact return value of this Python call. Trace the function step by step, then give the exact Python literal in <answer>...</answer>.\n'+q+('\nStrategy: '+h if h else '')
    begin='Predict the exact return value of this Python call.' if b=='crux' else 'Solve the graph problem.'
    end=('Return the exact Python literal' if b=='crux' else 'Return the integer')+' inside <answer>...</answer>. One line only. You may put a short calculation before the tag. No prose, code block, or restatement.'
    return begin+'\n'+q+('\nStrategy: '+h if h else '')+'\n'+end
def answer(b,a):
    s=a['y'].strip()
    if a['stop']=='length':return 'truncated',None
    if re.match(r'(?i)(hint|strategy|assistant|user|human|bot|question|提示|힌트)\s*[:：]',s):return 'role',None
    if len(s)>10000 or (len(s)>=500 and len(zlib.compress(s.encode(),1))<.15*len(s.encode())):return 'repetition',None
    m=re.search(r'<answer>(.*?)</answer>\s*$',s,re.S)
    if not m or s.count('<answer>')!=1:return 'format',None
    try:
        v=m[1].strip()
        if b=='erdos':
            check(re.fullmatch(r'[+-]?\d+',v),'integer')
            return '',int(v)
        return '',ast.literal_eval(v)
    except Exception:return 'literal',None
def audit_gold(b,x):
    if b=='crux':
        from reuse import checked
        code,args=x
        return ast.literal_eval(checked(code,[args])[0])
    adj,task,v=x
    if task=='triangles':return sum(len(adj[u]&adj[v]) for u in adj[v])//2
    if task=='diameter':return max(max(dist(adj,u).values()) for u in adj)
    left=set(adj);count=0
    while left:left.difference_update(dist(adj,min(left)));count+=1
    return count
def typed(x):
    if type(x) in (tuple,list):return type(x),tuple(map(typed,x))
    if type(x)==dict:return dict,frozenset((typed(k),typed(v)) for k,v in x.items())
    if type(x)==set:return set,frozenset(map(typed,x))
    return type(x),x
