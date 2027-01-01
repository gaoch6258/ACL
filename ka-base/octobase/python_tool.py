"""Single-use arithmetic / Python subset, no file, network or reflection builtins."""
import ast, builtins, json, math, resource, signal, sys
resource.setrlimit(resource.RLIMIT_AS,(192<<20,192<<20))
resource.setrlimit(resource.RLIMIT_CPU,(1,1))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
signal.alarm(2)
tree=ast.parse(sys.stdin.read(8192))
allowed='abs all any bool chr dict divmod enumerate filter float frozenset int isinstance len list map max min ord pow range repr reversed round set slice sorted str sum tuple zip Exception ValueError IndexError KeyError TypeError ZeroDivisionError bin oct hex next iter complex'
env={k:getattr(builtins,k) for k in allowed.split()}
buf=[]
def emit(*a,sep=' ',end='\n'):
    if len(buf)>128:raise ValueError()
    text=sep.join(map(str,a))+end
    if len(text)>4096:raise ValueError()
    buf.append(text)
env['print']=emit
methods=set('append extend remove pop sort reverse add discard update get items keys values setdefault copy union intersection difference count index find replace split join strip lower upper startswith endswith isdigit isalpha'.split())
for node in tree.body[:]:
    if isinstance(node,ast.Import) and len(node.names)==1 and node.names[0].name=='math' and not node.names[0].asname:
        tree.body.remove(node)
    elif isinstance(node,ast.ImportFrom) and node.module=='math' and not node.level:
        for a in node.names:
            if a.name.startswith('_') or a.asname:raise ValueError()
            env[a.name]=getattr(math,a.name)
        tree.body.remove(node)
for node in ast.walk(tree):
    if isinstance(node,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal,ast.ClassDef,ast.AsyncFunctionDef,ast.With,ast.AsyncWith,ast.Match)):
        raise ValueError()
    if isinstance(node,ast.Attribute):
        if node.attr.startswith('_') or not isinstance(node.ctx,ast.Load):raise ValueError()
        if node.attr not in methods and not (isinstance(node.value,ast.Name) and node.value.id=='math' and hasattr(math,node.attr)):raise ValueError()
    if isinstance(node,ast.Name) and node.id.startswith('_'):raise ValueError()
    if isinstance(node,ast.FunctionDef) and (node.decorator_list or node.name.startswith('_')):raise ValueError()
scope={'__builtins__':env,'math':math}
exec(compile(tree,'<tool>','exec',flags=0x1000000),scope)
print(json.dumps(''.join(buf)[:1024]))
