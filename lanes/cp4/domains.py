"""Independent complete-instance oracles. There is no sampler in this module."""
import ast
import itertools
import functools
import json
import math
import re
import subprocess
import sys
from pathlib import Path

def check(value):
    if not value:
        raise ValueError('invalid instance')

def unpack(s):
    match=re.search(r'```(?:json)?\s*(.*?)```',s,re.S|re.I)
    s=(match[1] if match else s).strip()
    def pairs(rows):
        check(len(dict(rows))==len(rows))
        return dict(rows)
    return json.loads(s,object_pairs_hook=pairs)

def literal(s):
    o=ast.literal_eval(s)
    check(len(repr(o))<=1024)
    return repr(o)

def block(s,lang):
    return re.findall(r'```'+lang+r'\s*\n(.*?)```',s,re.S|re.I)[-1].strip()

def decode(b,s):
    if b=='crux' and '```input' in s:
        return dict(code=block(s,'python'),x=literal(block(s,'input')))
    x=unpack(s)
    check(type(x)==dict)
    if b=='crux':
        return dict(code=x['code'].replace(chr(92)+chr(10),chr(10)).replace(chr(92)+'n',chr(10)),x=literal(repr(x['x'])))
    if b=='omega6':
        if x.get('kind')=='gcd' and isinstance(x.get('input'),list):
            x['a'],x['b']=x.pop('input')
        for key,aliases in {'m':['matrix'],'n':['input','number','field'],'b':['rhs']}.items():
            for alias in aliases:
                if key not in x and alias in x:
                    x[key]=x.pop(alias)
        if x.get('kind')=='gcd' and isinstance(x.get('input'),list):
            x['a'],x['b']=x.pop('input')
    return x

def integer(x):
    check(type(x)==int and abs(x)<=10**12)
    return x

def logic(s,names):
    check(type(s)==str and len(s)<=400)
    tree=ast.parse(s.strip(),mode='eval')
    def expr(node):
        if isinstance(node,ast.Name):
            check(node.id in names)
            return lambda a:a[node.id]
        if isinstance(node,ast.Constant) and type(node.value)==bool:
            return lambda a:node.value
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Not):
            op=expr(node.operand)
            return lambda a:not op(a)
        if isinstance(node,ast.BoolOp):
            ops=[expr(t) for t in node.values]
            fun=all if isinstance(node.op,ast.And) else any
            return lambda a:fun(t(a) for t in ops)
        if isinstance(node,ast.Compare) and len(node.ops)==1 and isinstance(node.ops[0],(ast.Eq,ast.NotEq)):
            u,v=expr(node.left),expr(node.comparators[0])
            return lambda a:(u(a)==v(a))==isinstance(node.ops[0],ast.Eq)
        raise ValueError('unsupported statement')
    return expr(tree.body)

def knights(x):
    names=list(x)
    check(2<=len(x)<=10 and names==list('ABCDEFGHIJ'[:len(x)]))
    ops=[logic(s,names) for s in x.values()]
    out=[]
    for bits in itertools.product([False,True],repeat=len(names)):
        a=dict(zip(names,bits))
        if all(t(a)==bit for t,bit in zip(ops,bits)):
            out.append(''.join('K' if bit else 'N' for bit in bits))
            check(len(out)==1)
    check(len(out)==1)
    return out[0]

def graph(x):
    import networkx as nx
    n=integer(x['n'])
    check(1<=n<=256 and type(x['edges'])==list)
    g=nx.Graph()
    g.add_nodes_from(range(n))
    for u,v in x['edges']:
        check(0<=integer(u)<n and 0<=integer(v)<n and u!=v and not g.has_edge(u,v))
        g.add_edge(u,v)
    q=x['query']
    if q=='triangles':
        check(0<=integer(x['node'])<n)
        return nx.triangles(g,x['node'])
    if q=='diameter':
        check(nx.is_connected(g))
        return nx.diameter(g)
    check(q=='components')
    return nx.number_connected_components(g)

def omega(x):
    import sympy as sp
    q=x['kind']
    if q=='gcd':
        check(min(integer(x['a']),integer(x['b']))>0)
        return math.gcd(x['a'],x['b'])
    if q=='factors':
        check(integer(x['n'])>1)
        return sorted(sp.factorint(x['n']))[-2]
    if q=='polygon':
        c,k=x['colors'],x['shift']
        check(type(c)==str and 3<=len(c)<=100 and set(c)<=set('RB?') and c.count('?')<=8)
        def hits(p,r):
            return sum(a=='R' and p[(i+r)%len(p)]=='B' for i,a in enumerate(p))
        if k=='completions':
            total=0
            for vals in itertools.product('RB',repeat=c.count('?')):
                it=iter(vals)
                p=''.join(next(it) if a=='?' else a for a in c)
                total+=any(hits(p,r)==p.count('R') for r in range(len(p)))
            return total
        check('?' not in c)
        if k=='max':return max(hits(c,r) for r in range(len(c)))
        return hits(c,integer(k))
    m=x['m']
    check(0<len(m)<=12 and 0<len(m[0])<=12 and all(len(r)==len(m[0]) for r in m))
    a=sp.Matrix([[integer(i) for i in r] for r in m])
    if q=='rank':return int(a.rank())
    check(a.rows==a.cols)
    if q=='det':return int(a.det())%1000
    check(q=='linear' and len(x['b'])==a.rows and a.det()!=0)
    y=a.inv()*sp.Matrix([integer(i) for i in x['b']])
    check(all(v.is_integer for v in y))
    return int(y[0])

def run_code(c,inputs):
    return cached_code(c,tuple(inputs))

@functools.lru_cache(maxsize=4096)
def cached_code(c,inputs):
    from reuse import checked
    return checked(c,inputs)

def serial_code(c,inputs):
    def once():
        p=subprocess.run([sys.executable,'-IS',str(Path(__file__).with_name('sandbox.py'))],
           input=json.dumps([c,inputs]),env={},cwd='/tmp',capture_output=True,text=True,timeout=3)
        check(p.returncode==0)
        return json.loads(p.stdout)
    a=once()
    check(a==once())
    return a

def solve(b,x):
    if b=='crux':return run_code(x['code'],[x['x']])[0]
    return dict(knights=knights,erdos=graph,omega6=omega)[b](x)

def split(b,x):
    if b=='crux':return x['code'],x['x']
    if b=='knights':slot=list(x)[-1]
    if b=='erdos':slot='node' if x['query']=='triangles' else 'edges'
    if b=='omega6':slot={'gcd':'b','factors':'n','linear':'b','rank':'m','det':'m','polygon':'colors'}[x['kind']]
    return dict(x,**{slot:'$'}),x[slot]

def join(b,p,i):
    if b=='crux':return dict(code=p,x=i)
    key,=[k for k,v in p.items() if v=='$']
    return dict(p,**{key:i})

def task(b,x):
    y=solve(b,x)
    p,i=split(b,x)
    check(join(b,p,i)==x)
    return dict(x=x,p=p,i=i,y=y)

def forward(b,x):
    if b=='crux':
        return 'Predict the exact return value of this Python call. Trace the function step by step, then give the exact Python literal in <answer>...</answer>.\n'+x['code']+'\nCall: f('+x['x']+')'
    if b=='knights':
        return ('Knights always tell the truth, knaves always lie. Each name in an expression means that person is a knight. Statements: '+json.dumps(x)+
            '. Reason through the identities and give a line per person in <answer>...</answer>, in the form (number) NAME is a knight or (number) NAME is a knave.')
    if b=='erdos':
        q=x['query']
        query={'components':'How many connected components are there?', 'diameter':'What is the diameter?',
               'triangles':f"How many triangles include node {x.get('node')}?"}[q]
        return f"Undirected graph with nodes 0 through {x['n']-1}. Edges: {x['edges']}. {query} Give the integer answer in <answer>...</answer>."
    k=x['kind']
    if k=='gcd':q=f"What is the greatest common factor of {x['a']} and {x['b']}?"
    if k=='factors':q=f"What is the second-largest distinct prime factor of {x['n']}?"
    if k=='det':q=f"Find the determinant modulo 1000 of {x['m']}."
    if k=='rank':q=f"Find the rank of {x['m']}."
    if k=='linear':q=f"Solve Ax=b for the first coordinate of x. A={x['m']}, b={x['b']}."
    if k=='polygon':
        t=x['shift']
        q=f"Regular polygon vertices clockwise are {x['colors']}. "
        if t=='completions':q+='How many RB completions admit a rotation sending every red vertex onto an initially blue one?'
        else:q+=('Maximize over all shifts.' if t=='max' else f'Rotate clockwise by {t} vertices.')+' How many red vertices land on originally blue ones?'
    return q+r' Present the answer in LaTeX format: \boxed{Your answer}'

def correct(b,t,s):
    if b=='omega6':return int(re.findall(r'\\boxed\{\s*([+-]?\d+)\s*\}',s)[-1])==t['y']
    a=re.findall(r'<answer>(.*?)</answer>',s,re.S)[-1].strip()
    if b=='knights':
        labels=re.findall(r'\b([A-J]) is a (knight|knave)\b',a,re.I)
        d={n.upper():('K' if v.lower()=='knight' else 'N') for n,v in labels}
        return len(labels)==len(d)==len(t['x']) and ''.join(d[k] for k in t['x'])==t['y']
    if b=='crux':return literal(a)==t['y']
    return int(a)==t['y']
