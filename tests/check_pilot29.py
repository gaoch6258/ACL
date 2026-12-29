from diagnostics.pilot29 import *
from types import SimpleNamespace as NS
from tempfile import TemporaryDirectory
from verify_native import Stream,create,Memory
from unittest.mock import patch
class StreamMock(Stream):
    backend=NS(check_preemption=lambda:0)
    def generate(self,jobs):
        for g in jobs:
            self.r=random.Random(g.sample_seed)
            yield from super().generate([g])
def write(file,d):
    file.parent.mkdir(exist_ok=True,parents=True)
    file.write_text(json.dumps(d))
def test():
    env=create("crux",None)
    p=Panel("P2",env,StreamMock(),lambda x:None,Memory(),set())
    with TemporaryDirectory() as t,patch('explore.draws',lambda p,req,*args:p.generate(req)):
        d=Path(t)
        f=lambda:run(p,d,write,lambda *x:None,lambda:False,cal=2,main=2)
        done,sec,sizes=f();print(done,sizes);assert sizes==[8,8]
        a=read(d/'formal.json');assert a['metrics']['macro']['delta']==0.
        assert f()[0]==done
        assert a==read(d/'formal.json')
        (d/'formal'/'S'/'0'/'validation.json').unlink()
        assert f()[0]==done
        assert a==read(d/'formal.json')
        print('passed deterministic replay, resume, zero and dedup')
if __name__=='__main__':test()
