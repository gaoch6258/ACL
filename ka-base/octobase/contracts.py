HEADER = ('<|im_start|>system\nYou are a helpful assistant. The assistant first thinks about the reasoning process in the '
          'mind and then provides the user with the answer. The reasoning process and answer are enclosed within <think> '
          '</think> and<answer> </answer> tags, respectively, i.e., <think> reasoning process here </think><answer> answer '
          'here </answer>.  Now the user asks you to solve a logical reasoning problem. After thinking, when you finally '
          'reach a conclusion, clearly state the identity of each character within <answer> </answer> tags. i.e., <answer> '
          '(1) Zoey is a knight\n(2) ... </answer>.\n<|im_end|>\n')
import ast,random,re,json,contextlib,io
import kk_score

def names(x):
    pool="Alina Ben Clara Daniel Elise Finn Grace Hugo Iris James Kate Liam Mia Nathan Olivia Peter Rose Sam Thomas Violet Will Yara".split()
    return dict(zip(x,random.Random(json.dumps(x,sort_keys=True)).sample(pool,len(x))))

def phrase(node,ids):
    if isinstance(node,ast.Name):return ids[node.id]+' is a knight'
    if isinstance(node,ast.Constant):return 'two plus two equals '+('four' if node.value else 'five')
    if isinstance(node,ast.UnaryOp):
        if isinstance(node.operand,ast.Name):return ids[node.operand.id]+' is a knave'
        return 'it is false that ('+phrase(node.operand,ids)+')'
    if isinstance(node,ast.BoolOp):
        sep=' and ' if isinstance(node.op,ast.And) else ' or '
        return '('+sep.join(phrase(n,ids) for n in node.values)+')'
    assert isinstance(node,ast.Compare)
    return '(the statements "'+phrase(node.left,ids)+'" and "'+phrase(node.comparators[0],ids)+'" have '+('the same' if isinstance(node.ops[0],ast.Eq) else 'different')+' truth values)'

def puzzle(x):
    ids=names(x)
    return 'Each islander is either a knight who always tells the truth or a knave who always lies. Or is inclusive.\n'+'\n'.join(
        f'{ids[k]} says that {phrase(ast.parse(v.strip(),mode="eval").body,ids)}.' for k,v in x.items())+'\nWho is a knight and who is a knave?'

# Start the list, never supply a name or a role. The entire response including
# this constant prefill is checked by the unchanged evaluator.
PREFILL = '\n\n</think>\n<answer>\n(1)'
def knight_input(p):
    assert p.startswith(HEADER) and p.endswith('<think>')
    return knight_prompt(p.split('<|im_start|>user\n',1)[1].split('<|im_end|>',1)[0].strip())
def knight_prompt(q):
    return ('Question: '+q+'\nList each person exactly once using the form "(number) Name is a knight" or "(number) Name is a knave". End the list with </answer>.\nAnswer:\n<think>'+PREFILL)

def identity(s,expected=None):
    with contextlib.redirect_stdout(io.StringIO()):
        a,z=kk_score.extract_solution('Assistant: <think>'+PREFILL+s)
        if not a or not kk_score.validate_response_structure(z):return ''
        keys=expected or re.findall(r'\b([A-Za-z]+)\s+is\s+a\s+(?:knight|knave)\b',a,re.I)
        if len(set(keys))!=len(keys) or len(keys)<2:return ''
        d=kk_score.parse_model_answer(a,keys)
    return json.dumps(d,sort_keys=True) if d else ''

def right(t,s):
    ids=list(names(t['x']).values())
    return identity(s,ids)==json.dumps(dict(zip(ids,['knight' if bit=='K' else 'knave' for bit in t['y']])),sort_keys=True)

def omega(x):
    k=x['kind'];m=x.get('m')
    if k=='gcd':q=f"Calculate the greatest common divisor of {x['a']} and {x['b']}."
    elif k=='factors':q=f"What is the second-largest distinct prime factor of {x['n']}?"
    elif k=='rank':q=f'Find the rank of the matrix:\n{m}'
    elif k=='det':q=f'Find the determinant of the following matrix. Round to the nearest integer, then give your answer modulo 1000:\n{m}'
    elif k=='linear':
        v='pabcdefghijk'
        eq=[' + '.join(f'{a}*{u}' for a,u in zip(row,v)).replace('+ -','- ')+f' = {y}' for row,y in zip(m,x['b'])]
        q='Solve '+', '.join(eq)+' for p.'
    else:
        c=x['colors'];r=x['shift']
        q=f'The colors of a regular polygon in clockwise order are {c}. R means red and B means blue. '
        if r=='completions':q+='How many ways to assign R or B to each ? allow a rotation sending all red vertices to initially blue locations?'
        else:q+=('Maximize over rotations. ' if r=='max' else f'Rotate clockwise by {r} vertices. ')+'How many red vertices land on initially blue locations?'
    return q+'\n\nPresent the answer in LaTex format: \\boxed{Your answer}'

def inverse(t):
    f=t['p']['kind']
    typ,op=dict(gcd=('positive integer','greatest common divisor of a and b'),factors=('positive integer with at least two distinct prime factors','second-largest distinct prime factor of n'),rank=('rectangular integer matrix','rank of m'),det=('square integer matrix','determinant of m modulo 1000'),linear=('integer vector','first coordinate of the integral solution of m*x=b'),polygon=('string of R and B, allowing ? for completions','number of red vertices landing on initially blue locations after the specified clockwise shift, maximized for max, or number of completions allowing all reds to land on blue for completions'))[f]
    return f'Find one {typ} replacing "$" so the {op} equals {t["y"]}.\n{json.dumps(t["p"])}\nYou may work it out first. Put only the missing value as JSON inside <answer>...</answer>. Do not return an object, key, or template.'

def response(b,s):
    if b=='knights':return identity(s)
    if b=='omega6':
        v=re.findall(r'\\boxed\{\s*([+-]?(?:\d+|\d{1,3}(?:,\d{3})+))\s*\}',s)
        return str(int(v[-1].replace(',',''))) if v and len(v[-1])<128 else ''
    v=re.findall(r'\\boxed\{([^{}]+)\}',s)
    return v[-1].strip() if v else ''
