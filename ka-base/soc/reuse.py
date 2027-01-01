"""Two independent isolated interpreters. Never fork the CUDA process."""
import atexit,json,select,subprocess,sys
from pathlib import Path
workers={}
def stop(k):
    p=workers.pop(k,None)
    if p:
        p.kill()
        p.wait()
def call(k,c,inputs):
    if k not in workers:
        workers[k]=subprocess.Popen([sys.executable,'-IS',str(Path(__file__).with_name('fork_oracle.py'))],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,cwd='/tmp',env={})
        atexit.register(stop,k)
    p=workers[k]
    try:
        p.stdin.write(json.dumps([c,inputs]).encode()+b'\n')
        p.stdin.flush()
        if not select.select([p.stdout],[],[],3)[0]:raise TimeoutError()
        result=json.loads(p.stdout.readline())
    except Exception:
        stop(k)
        raise
    if type(result)!=list:raise ValueError('invalid execution')
    return result
def checked(c,inputs):
    first=call(0,c,inputs)
    if first!=call(1,c,inputs):raise ValueError('unstable output')
    return first
