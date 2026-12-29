"""Run from release root with PYTHONPATH=. Optionally pass the original checkout."""
import hashlib,json,os,pickle,random,subprocess,sys,tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

def traces():
    import explore
    from field_budget import BANDS
    from verify_native import Stream,create,BaseKnights,Memory,cycle
    def trace(b,split):
        e=BaseKnights(None) if b=='knights' else create(b,None)
        p=Stream()
        p.backend=NS(omega_stream=True,calls=0)
        m=Memory()
        rng=random.Random(23)
        e.grade=lambda task,text:NS(correct=rng.randrange(2),answer_key=0)
        log=[]
        def gen(policy,gens,mode,seed,numeric,c):
            log.append(seed)
            return policy.generate(gens)
        with patch.object(explore,'draws',gen):
            for i in range(1,11):
                if split and i==6:
                    m,rng,p=pickle.loads(pickle.dumps((m,rng,p)))
                _,z=cycle(p,e,NS(world=1),i,lambda _:None,30000,m,'F4')
                assert z['solver_samples']==480
                log.append([z['future'],z['sets'],z['draft_only']])
        return hashlib.sha256(json.dumps(log,sort_keys=True).encode()).hexdigest()
    rows={b:trace(b,False) for b in BANDS}
    assert all(trace(b,True)==v for b,v in rows.items())
    print(json.dumps(rows))

def check():
    import seed_plan as sp
    for raw in ('-1','01','1.1','2147483645'):
        try:sp.parse(raw)
        except ValueError:continue
        raise AssertionError(raw)
    with tempfile.TemporaryDirectory() as d:
        sp.reserve(d,'F4','crux',4)
        sp.reserve(d,'F4','crux',4)
        with patch.object(sp,'TRAIN',117):
            try:sp.reserve(d,'F4','crux',4)
            except ValueError:pass
            else:raise AssertionError('foreign replica')
            be=NS(seed=sp.role(2),calls=111)
            try:
                with sp.evaluation(be,2):
                    assert (be.seed,be.calls)==(19,0)
                    be.calls=99
                    raise RuntimeError()
            except RuntimeError:pass
            assert (be.seed,be.calls)==(119,111)
    def run(seed,path='.'):
        return json.loads(subprocess.check_output([sys.executable,str(Path(__file__).resolve()),'child'],
            env=dict(os.environ,INA_TRAIN_SEED=str(seed),PYTHONHASHSEED='17',PYTHONPATH=str(Path(path).resolve())),cwd=path))
    outputs=[run(s) for s in (17,117,217,317)]
    if len(sys.argv)>1:assert outputs[0]==run(17,sys.argv[1])
    for b in outputs[0]:
        assert len({o[b] for o in outputs})==4
        print(b,'4 distinct streams, split replay OK',outputs[0][b][:12])
if __name__=='__main__':
    if sys.argv[1:]==['child']:traces()
    else:check()
