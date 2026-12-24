"""G-Zero for Knights and OMEGA6. No solution tokens in the training context."""
import ast,json,re,zlib
from contracts import puzzle,knight_prompt,names,identity,omega
from domains import knights as solve_k, omega as solve_o, logic

EX={
'knights':'''Build a Knights and Knaves puzzle with exactly one consistent assignment. Give every person A, B, C, ... (2 to 10 people) one statement. JSON keys are speaker letters in order. A letter in a statement means that person is a knight. Use Python logic: not, and, or, ==, != and parentheses. Prefer interlocking statements. Avoid self statements. Example:
<question>{"A":"not B","B":"C","C":"A or B"}</question><hint>Propagate the equality first and check the disjunction last.</hint>''',
'omega6':'''Choose one family and invent fresh integer inputs. JSON schemas:
{"kind":"gcd","a":126,"b":90} for two positive numbers
{"kind":"factors","n":84} for the second largest distinct prime factor
{"kind":"rank","m":[[3,4,5],[2,6,1]]} for matrix rank
{"kind":"det","m":[[3,7],[2,4]]} for a determinant modulo one thousand
{"kind":"linear2","m":[[2,1],[1,3]],"b":[5,5]} for the first coordinate of a unique integral solution
{"kind":"polygon","colors":"RRBBRB","shift":2} for red vertices landing on blue after a clockwise rotation. shift may also be "max" or "completions" (use ? for unknown colors only with completions).
Example:
<question>{"kind":"gcd","a":96,"b":144}</question><hint>Use successive remainders to find the common divisor.</hint>'''}
def prompt(b):
    return ('Invent one complete new problem. Use only <question>JSON</question><hint>strategy</hint>. '
            'Change the examples. Give a brief useful English strategy without any answers, numbers, new facts or questions.\n'+EX[b]+'\nWrite one fresh instance now.')
def prefix_for(b):
    return '<question>{"A":"' if b=='knights' else '<question>{"kind":"'
def check(t,k):
    if not t:raise ValueError(k)
def pairs(z):
    check(len(z)==len(dict(z)),'duplicate_key')
    return dict(z)
def encode(x):return json.dumps(x,sort_keys=True,ensure_ascii=True)
def clean(b,x):
    check(type(x)==dict,'object')
    if b=='knights':
        check(2<=len(x)<=10 and set(x)==set('ABCDEFGHIJ'[:len(x)]),'speakers')
        out={}
        for k in sorted(x):
            s=x[k]
            check(type(s)==str and 0<len(s)<=180 and re.fullmatch('[A-Ja-z !=()]+',s),'statement')
            t=ast.parse(s.strip(),mode='eval')
            check(any(isinstance(n,ast.Name) for n in ast.walk(t)) and not any(isinstance(n,ast.Constant) for n in ast.walk(t)),'nonlogical')
            check(all(n.id in x for n in ast.walk(t) if isinstance(n,ast.Name)),'unknown_speaker')
            logic(s,x)
            out[k]=ast.unparse(t.body)
        return out
    f=x['kind']
    check(isinstance(f,str),'kind')
    if f=='linear2':x['kind']=f='linear'
    schema={'gcd':{'a','b'},'factors':{'n'},'rank':{'m'},'det':{'m'},'linear':{'m','b'},'polygon':{'colors','shift'}}
    check(f in schema and set(x)==schema[f]|{'kind'},'schema')
    if f=='gcd':check(type(x['a']) is int and type(x['b']) is int,'integer')
    if f=='gcd' and x['a']>x['b']:x['a'],x['b']=x['b'],x['a']
    if f=='polygon':
        c=x['colors'];k=x['shift']
        check(type(c)==str and {'R','B'}<=set(c) and 3<=len(c)<=100,'colors')
        check((k=='completions' and 0<c.count('?')<=8) or
              ('?' not in c and (k=='max' or type(k)==int and 0<k<len(c))),'shift')
    if 'm' in x:
        m=x['m']
        check(type(m)==list and 2<=len(m)<=12 and all(type(t)==list and 2<=len(t)<=12 for t in m),'matrix')
        if f=='linear':check(type(x['b'])==list,'rhs')
    return x
def parse(b,q):
    check(len(q)<=2500,'size')
    return clean(b,json.loads(q,object_pairs_hook=pairs))
EXAMPLES={b:{encode(parse(b,s)) for s in re.findall(r'\{[^{}]+\}',ex)} for b,ex in EX.items()}
def canonical(b,q,h):
    check(14<=len(h)<=240 and re.search('[A-Za-z]',h) and not re.search(
        r'[\d?=<>\x60{}\[\]\\]|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|true|false|assume|suppose|given that|instead|answer is|result is|solution is|must be a|is a knight|is a knave|what|how many|find the number)\b',h,re.I),'bad_hint')
    x=parse(b,q)
    check(encode(x) not in EXAMPLES[b],'copied_example')
    if b=='knights':
        solve_k(x)
        return puzzle(x),x,'knights'
    try:solve_o(x)
    except (IndexError,ArithmeticError) as exc:raise ValueError('domain') from exc
    return omega(x),x,'linear2' if x['kind']=='linear' else x['kind']
def ask(e,b,q,h=''):
    tip=('Strategy: '+h+'\n') if h else ''
    if b=='knights':return knight_prompt(tip+q)
    return e.chat(tip+q+'\nKeep the calculation brief. End immediately after the boxed integer, followed by </answer>.')+'Assistant: <answer>'
def answer(b,a,x):
    s=a['y'].strip()
    if not a['ids'] or a['stop']!='stop':return 'truncated',None
    if re.match(r'(?i)(hint|strategy|assistant|user|human|bot|question)\s*[:：]',s):return 'role',None
    if len(s)>10000 or (len(s)>=500 and len(zlib.compress(s.encode(),1))<.15*len(s.encode())):return 'repetition',None
    if b=='knights':
        if not s.endswith('</answer>'):return 'format',None
        y=identity(s,list(names(x).values()))
        return ('',y) if y else ('identity',None)
    m=re.search(r'\\boxed\{\s*([+-]?\d+(?:,\d{3})*)\s*\}\s*\.?\s*(?:</answer>)?$',s)
    if not m or s.count('\\boxed')!=1 or len(m[1])>64:return 'format',None
    return '',int(m[1].replace(',',''))
def audit_gold(b,x):
    if b=='omega6':return solve_o(x)
    return encode(dict(zip(names(x).values(),('knight' if a=='K' else 'knave' for a in solve_k(x)))))
