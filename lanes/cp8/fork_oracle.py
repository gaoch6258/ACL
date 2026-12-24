"""Preload the isolated interpreter. Each check runs the original sandbox in a fresh child."""
import ast, builtins, io, json, os, resource, signal, sys
path=os.path.join(os.path.dirname(__file__),'sandbox.py')
with open(path,'rb') as f:code=compile(f.read(),path,'exec')
for line in sys.stdin:
    rd,wr=os.pipe()
    pid=os.fork()
    if not pid:
        os.close(rd)
        os.close(0)
        os.dup2(wr,1)
        os.close(wr)
        sys.stdin=io.StringIO(line)
        try:
            exec(code,{'__name__':'__main__','__file__':path})
            sys.stdout.flush()
        except BaseException:os._exit(1)
        os._exit(0)
    os.close(wr)
    with os.fdopen(rd,'rb') as f:result=f.read()
    status=os.waitpid(pid,0)[1]
    if status:result=b'null\n'
    sys.stdout.buffer.write(result)
    sys.stdout.buffer.flush()
