import json,math,sys
from pathlib import Path
def validate(out):
    d=Path(out)
    cfg=json.loads((d/'config.json').read_bytes())
    assert cfg['revision']=='vd-env-v2' and cfg['G']==cfg['votes']==8
    assert cfg['eval_seq']==24 and cfg['labels']=='environment' and not cfg['paired']
    r,=list((d/'rounds').glob('round-*.json'))
    a=json.loads(r.read_bytes())
    costs={x['tag'].split('/')[-1]:x for x in a['cost']}
    assert len(costs)==len(a['cost'])
    detail=a['detail']
    assert all(math.isfinite(x) for x in [a['grad_norm'],a['stats']['kl'],detail['challenger']['grad'],detail['challenger']['kl']])
    assert detail['proposer']['mask']['digest']!=detail['curriculum']['mask']['digest']
    for name,n,key in [('proposer',16,'generate'),('curriculum',32,'regenerate')]:
        u=detail[name]
        assert len(u['proposals'])==n and u['mask']['calls']>0 and u['valid']==len(u['votes'])==len(u['draws'])
        assert u['draws']==[8]*u['valid'] or (cfg['early'] and name=='curriculum' and all(z==8 or (z==6 and h==6) for z,(_,h) in zip(u['draws'],u['votes'])))
        count=sum(x['groups']*x['n'] for tag,x in costs.items() if tag in ('vd-vote-'+key,'vd-tail-'+key))
        assert count==sum(u['draws'])
        assert u['valid']==0 or count==u['ballot']['calls']
    pool=[(i,h) for i,h in detail['curriculum']['votes'] if 3<=h<=5]
    assert pool[:2 if cfg['smoke'] else 32]==[(z['proposal'],z['consensus']) for z in detail['results']]
    assert len(detail['results'])==a['unique'] and a['solver_samples']==8*a['unique']
    assert sum(0<z['h']<8 for z in detail['results'])==a['mixed']
    if a['unique']:
        assert costs['solver']['groups']==a['unique'] and costs['solver']['n']==8
        assert costs['solver']['model']==costs['vd-vote-regenerate']['model']
    votes=[x for k,x in costs.items() if k.startswith('vd-')]
    sec=sum(x['sec'] for x in votes)
    total=sum(a['timing'][0].values())
    return dict(seq=cfg['train_seq'],early=cfg['early'],r=a['round'],mixed=a['mixed'],accepted=len(pool),eligible=detail['curriculum']['valid'],answers=sum(x['n']*x['groups'] for x in votes),seconds=round(total,3),vote_sec=round(sec,3),vote_tps=round(sum(x['tokens'] for x in votes)/sec,1) if sec else 0,accepted_h=round(len(pool)*3600/total,1),preempt=sum(x['preemptions'] for x in costs.values()),peak=round(a['peak_gib'],2),updates=a['updates'])
if __name__=='__main__':
    for path in sys.argv[1:]:print(json.dumps(validate(path)))
