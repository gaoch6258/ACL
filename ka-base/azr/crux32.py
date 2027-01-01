"""Training-only serialization for the OctoThinker CRUX proposer."""
import ast,json
MARK = '```python\nx = '
def request(e,k,refs):
    aim='predict the return value' if k=='deduction' else 'infer the input from the return value'
    p=('Design one original Python reasoning problem to '+aim+'. Write only a Python code block. '
       'First assign a concrete Python literal to x. Then define def f(x): using that single argument. '
       'Use multiple transformations and return a literal value. The function must work on the chosen input. '
       'No imports, IO, external state, calls outside the function, or printed solutions. Close with three backticks.')
    if refs:
        p+='\nPrior model examples for inspiration. Vary the computation.'
        for t in refs:
            z=t['x']
            if len(z['code'])+len(z['x'])<740:p+='\n'+MARK+z['x']+'\n'+z['code']+'\n```'
    return e.chat(p)+MARK
def parse(y):
    text='x = '+y.split('```',1)[0].rstrip()
    if len(text)>2400: raise ValueError('size')
    tree=ast.parse(text)
    a,f=tree.body
    if not (isinstance(a,ast.Assign) and len(a.targets)==1 and isinstance(a.targets[0],ast.Name)
        and a.targets[0].id=='x' and isinstance(f,ast.FunctionDef) and f.name=='f' and not f.decorator_list
        and len(f.args.args)==1 and f.args.args[0].arg=='x' and not f.args.posonlyargs and not f.args.kwonlyargs
        and not f.args.vararg and not f.args.kwarg and not f.args.defaults and any(isinstance(n,ast.Return) for n in ast.walk(f))):
        raise ValueError('shape')
    x=ast.literal_eval(a.value)
    raw=json.dumps(x,allow_nan=False)
    if repr(json.loads(raw))!=repr(x):raise ValueError('non-json input')
    code=ast.get_source_segment(text,f)
    if len(repr(x))>1024: raise ValueError('size')
    return dict(code=code,x=repr(x))
