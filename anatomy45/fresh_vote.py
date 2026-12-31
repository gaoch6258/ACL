"""Fresh blind ballots. Recompile only after the blind cycle has finished."""
import sys,os,time,json,copy
from pathlib import Path as P
from unittest.mock import patch
import native_run as nr
import majority,torch
from diagnostics.paired import load_pin
from rsi.core.config import from_dict
from field_budget import BANDS
from set_env import build,create
from rsi.train.local_ckpt import sha

src,out=map(P,sys.argv[1:3])
r=int(sys.argv[3])
st,p=load_pin(src/'pins'/f'r{r}')
m=st['meta'];b=p['bench'];cache=P(os.environ['RSI_NODE_CACHE'])
assert m['arm']=='F4' and m['size']==4 and m['label_source']=='strict_vote_5_of_8'
assert b==os.environ['INA_BENCH'] and torch.cuda.device_count()==1
assert str(torch.cuda.get_device_properties(0).uuid).lower()==os.environ['INA_EXPECTED_UUID'][4:].lower()
cfg=from_dict(m['config']);cfg.policy.model=str(cache/'models/Qwen3-4B-Base')
env=create(b,str(cache/cfg.env.data_dir));truth=create(b,None)
env.unlabeled_training=True
if b=='omega6':
    for part in env.parts.values():part.unlabeled_training=True
comm=nr.Comm();assert comm.world==1
group=nr.actors(cfg)
for i,a in enumerate(group):a.load_state(st['actors'][i]['adapter'],None)
pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0]);be=pol.backend
be.omega_stream=True;be.stream_tokens=env.solver_max_tokens;be.eos_ids=[151645,151643]
assert be.capacity['max_num_seqs']==24 and be.capacity['blocks']*.98>=be.capacity['required']
nr.atomic(out/'capacity.json',be.capacity)
router=nr.Router(group,pol,comm);router.publish(r)
identity=dict(bench=b,pin=p['sha256'],script=sha(P(__file__)),round=r,protocol='fresh-8-v1')
def read(path):return json.loads(path.read_bytes())
if (out/'identity.json').exists():assert read(out/'identity.json')==identity
else:nr.atomic(out/'identity.json',identity)
def block(i):
    start=time.monotonic();ballots=[];real=majority.vote
    def capture(name,answers):
        rewards,v=real(name,answers)
        ballots.append((v,[s for (_,s,cut),ok in zip(answers,rewards) if ok and not cut]))
        return rewards,v
    def select(k):
        router.select(k);be.seed=610000+100*i+k
    router.calls=[0]*3;router.active=None;be.stream_stats=[]
    with patch.object(majority,'vote',capture):
        _,z=nr.cycle(pol,env,comm,1008+i+1,select,30000,copy.deepcopy(st['memory']),'F4')
    assert be.check_preemption()==0 and len(ballots)==60
    rows=sorted(z['sets'],key=lambda t:(t['role']!='inspire',t['chain'],t['row'] or 0))
    records=[]
    for t,(v,wins) in zip((a for s in rows for a in s['items']),ballots,strict=True):
        assert t['vote']==v and len(wins)==t['hits']
        correct=None;valid=True
        try:task=build(truth,t['obj'],z['mode'])
        except (ValueError,TypeError,ArithmeticError,IndexError,KeyError,RecursionError):valid=False
        if valid:
            assert task['key']==t['key'] and task['task'].gold is not None
            if wins:
                grades=[bool(truth.grade(task['task'],s).correct) for s in wins]
                assert len(set(grades))==1
                correct=grades[0]
        records.append(dict(vote=v,truth_available=valid,correct=correct,solver=t['solver'],key=t['key']))
    return dict(identity=identity,index=i,seconds=time.monotonic()-start,rows=records)
total=3*len(BANDS[b]);elapsed=0;files={}
for i in range(total):
    if nr.stopping or (out/'HOLD').exists():sys.exit(75)
    f=out/f'b{i:04}.json'
    if not f.exists():nr.atomic(f,block(i))
    x=read(f);assert x['identity']==identity and x['index']==i and len(x['rows'])==60
    elapsed+=x['seconds'];files[f.name]=sha(f)
    nr.atomic(out/'progress.json',dict(done=i+1,total=total,rate=3600*(i+1)/elapsed,time=time.time(),pre=0,eval_pre=0))
nr.atomic(out/'complete.json',dict(identity=identity,files=files,done=total,total=total))
pol.close()
