"""CPU-only OctoVD format, vote, and accounting regression. No model weights or panels."""
import os,sys,json,contextlib,io
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'octobase'))
os.environ.update(CUDA_VISIBLE_DEVICES='',GB_Q23='4',VD_EARLY='1',VD_VOTES='8',VD_PAIRED='0',OCTO_ARM='OctoVD')
import vd,runtime,torch
assert __debug__ and not torch.cuda.is_available()
assert [x for x in range(9) if vd.accepted(x,8)]==[3,4,5]
def row(y,stop='stop'):return dict(y=y,stop=stop,ids=[7])
def proposal(x):return row(json.dumps(x)+'</question>')
e=object.__new__(runtime.Engine)
cases={'crux':dict(code='def f(x): return x + 2',x=3),
       'knights':{'A':'A or B','B':'not A'},
       'erdos':dict(n=4,edges=[[1,2]],query='components'),
       'omega6':dict(kind='gcd',a=12,b=9)}
tasks={}
for b,x in cases.items():
    assert vd.problem_prompt(e,b).endswith('<question>\n')
    t=vd.parse(b,proposal(x));assert t,b
    assert not vd.parse(b,row(json.dumps(x)))
    assert not vd.parse(b,row(json.dumps(x)+'</question>','length'))
    assert not vd.parse(b,row('{} garbage</question>'))
    tasks[b]=t
assert tasks['crux']['y']=='5'
assert not vd.parse('knights',proposal({'A':'B','B':'A'}))
assert not vd.parse('crux',proposal({'x':2,'code':'def g(x): return x'}))
assert not vd.parse('erdos',proposal(dict(n=2,edges=[[0,0]],query='components')))
print('PASS 4 domains, valid/invalid, CRUX isolated oracle and Knights uniqueness')
class FakeEngine:
    def __init__(self):
        self.cache_config=NS(block_size=16,enable_prefix_caching=False,num_gpu_blocks=99999)
        self.scheduler=[NS(num_cumulative_preemption=0,scheduler_config=NS(max_num_seqs=48))]
    def generate(self,inputs,params,use_tqdm=False):
        self.stop=params[0].stop
        return [NS(outputs=[NS(text=self.reply,token_ids=[13],finish_reason='stop') for _ in range(p.n)]) for p in params]
e.tok=NS(encode=lambda *a,**k:[1]);llm=FakeEngine();e.llm=NS(llm_engine=llm,generate=llm.generate)
e.meter=[];e.epoch='10/';e.label='cpu'
with patch.dict(sys.modules,vllm=NS(SamplingParams=NS)):
    for b,y in [('erdos','3'),('crux','5')]:
        os.environ['INA_BENCH']=b
        t=tasks[b];p=vd.ask(e,b,t)
        assert p.endswith('<answer>')
        for label in ['vd-vote-generate','vd-vote-regenerate','vd-tail-regenerate','solver']:
            llm.reply=y+'</answer>'
            with contextlib.redirect_stdout(io.StringIO()):out=e.gen(label,[p],8,512)[0]
            assert len(out)==8 and llm.stop==['</answer>']
            for a in out:
                assert a['ids']==[13] and vd.choice(b,t,a)!=None and vd.hit(b,t,a)
                for bad in [row('<answer>'+y),row(a['y'],'length'),row(a['y']*2)]:
                    assert vd.choice(b,t,bad)==None and vd.hit(b,t,bad)==0
        for label in ['generate','regenerate']:
            llm.reply='{}'+'</question>'
            with contextlib.redirect_stdout(io.StringIO()):out=e.gen(label,[vd.problem_prompt(e,b)],1,768)
            assert llm.stop==['</question>'] and out[0][0]['y']==llm.reply
        e.epoch='eval/';llm.reply=y
        with contextlib.redirect_stdout(io.StringIO()):out=e.gen('test',['test'],1,512,True)
        assert llm.stop is None and out[0][0]['y']==y and e.meter[-1]['limit']==24
        e.epoch='10/'
    assert vd.hit('omega6',tasks['omega6'],row(r'\boxed{3}'))==1
    assert vd.choice('omega6',tasks['omega6'],row(r'\boxed{3}'))==3
    t=tasks['knights'];a,b=vd.names(t['x']).values()
    ans=row(f' {a} is a knight\n(2) {b} is a knave</answer>')
    assert vd.hit('knights',t,ans) and vd.choice('knights',t,ans)
print('PASS Solver, vote, strict rejection, generated ids, no change to eval')
class Ballot:
    def __init__(self):self.calls=[]
    def gen(self,tag,ps,n,cap):
        self.calls.append((tag,len(ps),n))
        return [[row(f'<answer>{x}</answer>') for x in (p[-n:] if tag.startswith("vd-tail-") else p[:n])] for p in ps]
for tag in ['generate','regenerate']:
    m=Ballot();t=tasks['erdos']
    votes,draws,log=vd.ballot(m,tag,'erdos',[(0,t),(1,t)],['33331212','33333333'])
    assert len(votes)==2 and vd.accepted(votes[0],8) and not vd.accepted(votes[1],8)
    assert draws==([8,8] if tag=='generate' else [8,6])
    assert log['parsed']==log['calls']==sum(draws)
    assert log['low']==0 and log['high']==1
print('PASS exact 8-vote scores, regenerate tail and high-consensus early rejection')
