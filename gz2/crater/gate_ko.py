"""Reject stale, empty, divergent, preempted, slow or non-resumable trials."""
import json,sys,math,os
from pathlib import Path
def require(ok,why):
    if not ok:raise RuntimeError(why)
def qualify(p,b,n):
    p=Path(p)
    load=lambda s:json.loads((p/s).read_bytes())
    cfg=load('config.json')
    require(cfg['bench']==b and cfg['base']==f'Qwen3-{n}B-Base' and cfg['revision']=='GZ2-KO'
            and cfg['smoke'] and cfg['questions']==30000 and cfg['seed']==17 and cfg['G']==8 and cfg['rank']==16,'protocol')
    w=[json.loads(r.read_bytes()) for r in sorted((p/'rounds').glob('round-??????.json'))]
    require(4<=len(w)<=6 and [r['round'] for r in w]==list(range(1,len(w)+1)),'trial rounds')
    log=(p/'run.log').read_text()
    require('RESTART_REQUIRED' in log and 'RESTORE_CHECK 1 ' in log and log.count('P0_LOGPROB')>=2,'cross-process restore')
    s=load('schedule.json')
    require(s['groups']==25 and s['limit']==24 and s['restored']==s['before'] and s['preemptions']==0,'online24')
    count=valid=good=seconds=kept=0
    for r in w:
        d=r['detail'];u=r['unique'];count+=u;valid+=d['pool_valid']
        seconds+=sum(r['timing'][0].values())
        kept+=d['accepted_pairs']
        require(u==len(d['results']) and r['solver_samples']==8*u and r['questions']==count and
                sum(t['accepted_pairs'] for t in d['results'])==d['accepted_pairs']==r['stats']['live']//2,'counts')
        require(d['audit'].get('scored',0)==min(6,d['pool_valid']) and not d['audit'].get('unscored',0),'audit')
        require(r['cost'] and all(z['preemptions']==0 for z in r['cost']),'KV preemption')
        g=[r['grad_norm'],d['challenger']['grad'],r['stats'].get('margin_change',0.)]
        require(all(math.isfinite(v) for v in g),'gradient or margin')
        ok=min(g)>0 and d['challenger_valid']>0
        good+=int(ok)
    t=load('PASS')
    require(t==dict(questions=count,round=len(w),updates=w[-1]['updates']) and
            set(t['updates'])=={'solver','proposer'} and min(t['updates'].values())>=2 and good>=2 and ok,'dual training')
    require(load('ckpt/latest.json')=='round-%06d'%len(w),'stale snapshot')
    floor={'4':500,'8':350}[n]
    qph=count*3600/seconds
    require(count>=4*len(w) and valid>=8*len(w) and qph>=floor,'insufficient throughput or pool: '+str((count,valid,qph)))
    return dict(t,bench=b,base=cfg['base'],qph=round(qph,1),minimum=floor,valid=valid,pairs=kept,
                positive_rounds=good,preemptions=0,peak_gib=max(r['peak_gib'] for r in w))
if __name__=='__main__':print(json.dumps(qualify(*sys.argv[1:])))
