from check_paired import Synthetic,Memory,Stream,create,NS,patch
from diagnostics.inspiration import nc,block,digest,summarize
from field_budget import BANDS
env=create('crux',None)
env.grade=lambda task,s:NS(correct=0,answer_key=None)
m=Memory()
comm=NS(world=1)
real=nc.cycle
with patch('explore.draws',lambda policy,gens,*a:policy.generate(gens)):
    for i in range(1,len(BANDS['crux'])+1):
        real(Stream(),env,comm,i,lambda i:None,60,m,'F2')
    with patch.object(nc,'cycle',lambda *a:real(*a[:-1],'F2')):
        a,b=[block(Synthetic(),env,comm,lambda i:None,m,100001) for _ in range(2)]
        assert digest(a)==digest(b) and a['fallback']['draft']==6
        assert summarize([a['stats']])['inspired']['n']==36
        print('populated feedback and inherited columns OK')
        from diagnostics.inspiration import matched,Tape
        import tempfile,json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as root:
            def run(tape):return block(Synthetic(),env,comm,lambda i:None,m,100001,tape)
            f=Path(root)/'100001.json'
            def save(p,z):p.write_text(json.dumps(z))
            z0=matched(run,f,0,'r0',save)
            with patch.object(Synthetic,'generate',side_effect=RuntimeError('unexpected resample')):
                assert matched(run,f,0,'r0',save)==z0
            assert matched(run,f,100,'r0',save)['fixed_tape']==z0['fixed_tape']
            try:matched(run,f,0,'wrong',save)
            except AssertionError:pass
            else:raise AssertionError('wrong adapter')
            v=json.loads(f.read_text())
            v['tape']['control'][0]['key']='invalid'
            v['sha']=digest(v['tape'])
            save(f,v)
            try:matched(run,f,100,'r0',save)
            except AssertionError as err:assert 'input drift' in str(err)
            else:raise AssertionError('missed drift')
            print('recorded controls, scoring, R0 and input drift rejection OK')
