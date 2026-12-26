"""Join the original Erdős launcher's training prefix to its full R0 evaluation.

Only for the four E3 arms at revision 6f068d8, stopped at the R0 handoff.
Both stages have the same 30k training policy. Only the evaluation limit and
run name differ. Keep the original inputs, and publish the new pointer last.
"""
from pathlib import Path
import copy, fcntl, json, os, sys
import torch
from rsi.train.local_ckpt import LocalMirror, atomic, latest, sha

R0='round-000000.pt'
R10='round-000010.pt'

def read(p):
    return json.loads(p.read_bytes())

def check_meta(a,b,arm):
    assert arm in ('H0','H1','H5','H0F') and a['arm']==arm
    assert a['sources']['native_run.py']=='16a438ca1fa69e82bea4ce8d6304d004cf601b48fadb6bc6e84f34cd8310f46e'
    assert a['config']['env']['name']=='erdos' and a['sampling']=='E3' and a['h_start']==0
    assert a['delayed']==(arm in ('H1','H5')) and a['student_feedback']==(arm in ('H5','H0F'))
    x=copy.deepcopy(a)
    cfg=x['config']
    assert cfg['name']==f'native-{arm}-erdos-trial' and cfg['run']['eval_limit']==32
    assert cfg['run']['question_budget']==30000 and cfg['run']['eval_every_questions']==1024
    cfg['name']=f'native-{arm}-erdos-formal'
    cfg['run']['eval_limit']=0
    assert x==b, 'training metadata mismatch'

def load_state(d,name,digest,meta,r):
    p=d/'ckpt'/name
    assert sha(p)==digest==(p.parent/(name+'.sha256')).read_text().strip()
    state=torch.load(p,map_location='cpu',weights_only=False)
    assert state['meta']==meta and state['version']==state['round']==r and state['questions']==60*r
    assert not state['pending'] and len(state['actors'])==3 and len(state['digests'])==3
    assert state['stale']<8 and len(state['rng'][0]['calls'])==3
    return state

def write_once(path,data):
    if not path.exists():
        atomic(path,lambda f:f.write(data))
    assert path.read_bytes()==data

def join(home,cache,arm):
    src=home/'trial'
    dst=home/'formal'
    assert (home/'phase').read_text().strip()=='paused' and not (home/'released').exists()
    assert (home/'state').read_text().split()[0]=='zero'
    old=read(src/'config.json')
    new=read(dst/'config.json')
    check_meta(old,new,arm)
    gate=read(src/'PASS.json')
    assert gate['arm']==arm and gate['groups']==600 and gate['preemptions']==0
    assert gate['sources']==old['sources'] and gate['trial_qph']>=gate['min_qph']>=360
    assert gate['feedback']==(48 if old['student_feedback'] else 0)
    assert latest(src/'ckpt')==R10
    pin=read(dst/'pins/r0/READY.json')
    assert sha(dst/'pins/r0/state.pt')==pin['sha256']
    assert pin['arm']==arm and pin['round']==0
    base=load_state(dst,R0,pin['sha256'],new,0)
    ev=read(dst/'evals.jsonl')
    assert base['evals']==[ev] and ev['agents']['C']['total']==296 and ev['questions']==ev['round']==0
    assert ev['eval_preemptions']==0 and ev['eval_max_seqs']==24
    assert read(dst/'zero.json')=={'000000-test.json':sha(dst/'assess/q000000/C/eval/000000-test.json')}
    del base
    train=load_state(src,R10,gate['trial_sha256'],old,10)
    assert [(ev['questions'],ev['agents']['C']['total']) for ev in train['evals']]==[(0,32),(600,32)]
    assert all(a['optimizer']['state'] for a in train['actors'])
    if old['student_feedback']: assert len(train['memory'].h_feedback)==9
    # Retain adapters, optimizer moments, dataset memory, RNG and decode counters.
    train['meta']=new
    train['evals']=[ev]
    (dst/'rounds').mkdir(exist_ok=True)
    for r in range(1,11):
        p=src/'rounds'/f'round-{r:06d}.json'
        row=read(p)
        assert row['round']==r and row['questions']==60*r and row['arm']==arm and not row['train_preemptions']
        assert row['h_stage']==-1 and row['h_active']==[True]*3
        assert row['channels'].get('feedback_cells',0)==(48 if r==10 and old['student_feedback'] else 0)
        out=dst/'rounds'/p.name
        # Preserve logged observations, including the original launcher stage.
        write_once(out,p.read_bytes())
        os.utime(out,ns=(p.stat().st_atime_ns,p.stat().st_mtime_ns))
    mirror=LocalMirror(dst,cache/'ckpt',3)
    try:
        assert latest(mirror.remote) in (R0,R10)
        if latest(mirror.remote)==R0:
            mirror.save(R10,train)
        mirror.flush()
        assert latest(mirror.local)==latest(mirror.remote)==R10
        digest=sha(mirror.remote/R10)
        assert digest==sha(mirror.local/R10)
        done=load_state(dst,R10,digest,new,10)
        assert done['digests']==train['digests'] and done['evals']==[ev]
        assert done['rng'][0]['calls']==train['rng'][0]['calls']
        assert done['memory'].__dict__.keys()==train['memory'].__dict__.keys()
        for a,b in zip(train['actors'],done['actors']):
            assert a['adapter'].keys()==b['adapter'].keys()
            assert all(torch.equal(v,b['adapter'][k]) for k,v in a['adapter'].items())
            assert a['optimizer']['param_groups']==b['optimizer']['param_groups']
            for k,values in a['optimizer']['state'].items():
                for name,v in values.items():
                    other=b['optimizer']['state'][k][name]
                    assert torch.equal(v,other) if torch.is_tensor(v) else v==other
        report=dict(arm=arm,round=10,questions=600,source=gate['trial_sha256'],
                    sha256=digest,zero=pin['sha256'],digests=done['digests'],calls=done['rng'][0]['calls'])
        write_once(dst/'prefix.json',json.dumps(report,sort_keys=True).encode())
        return report
    finally:
        mirror.close()

if __name__=='__main__':
    assert __debug__
    home=Path(sys.argv[1]).resolve()
    with (home/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('PREFIX_OK',join(home,Path(os.environ['RSI_NODE_CACHE']),sys.argv[2])['sha256'])
