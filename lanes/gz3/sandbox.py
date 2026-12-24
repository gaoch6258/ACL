"""Literal I/O for model programs. Run with python -IS in the offline validation container."""
import ast
import builtins
import json
import resource
import signal
import sys

resource.setrlimit(resource.RLIMIT_AS,(192<<20,192<<20))
resource.setrlimit(resource.RLIMIT_CPU,(1,1))
signal.alarm(2)
code,inputs=json.load(sys.stdin)
tree=ast.parse(code)
assert tree.body and all(isinstance(x,ast.FunctionDef) and not x.decorator_list for x in tree.body)
for x in ast.walk(tree):
    if isinstance(x,(ast.ImportFrom,ast.Import,ast.Global,ast.Nonlocal,ast.ClassDef,ast.AsyncFunctionDef)):
        raise ValueError()
    if isinstance(x,ast.Attribute) and (x.attr.startswith('_') or x.attr in ('format','format_map')): raise ValueError()
    if isinstance(x,ast.Name) and x.id.startswith('_'): raise ValueError()
allowed='abs all any bool chr dict divmod enumerate filter float frozenset int isinstance len list map max min ord pow range repr reversed round set slice sorted str sum tuple zip Exception ValueError IndexError KeyError TypeError ZeroDivisionError bin oct hex next iter complex'
ns={'__builtins__':{k:getattr(builtins,k) for k in allowed.split()}}
exec(compile(tree,'<model>','exec',flags=0x1000000),ns)
outputs=[]
for inp in inputs:
    result=ns['f'](*ast.literal_eval('('+inp+',)'))
    s=repr(result)
    if len(s)>1024:raise ValueError()
    ast.literal_eval(s)
    outputs.append(s)
print(json.dumps(outputs))
