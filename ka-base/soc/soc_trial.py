"""Isolated SoC trial checks after a real process restart."""
import json,math
from runtime import save

def accept(root,st):
    rows=[json.loads(p.read_bytes()) for p in sorted((root/'rounds').glob('round-*.json'))]
    assert len(rows)==st['step'] and rows[-1]['questions']==st['q']==8*len(rows)
    signal={'solver':0,'proposer':0}
    for z in rows:
        d=z['detail'];s=z['stats']
        assert d['gate']=='exec-hard-v2' and d['seeds']>=8 and len(d['proposal_scores'])==32
        assert 8<=d['pool']<=16384 and z['solver_samples']==64
        assert all(math.isfinite(s[k]) for k in ('grad','kl','clip_fraction','max_ratio_delta'))
        for norms in s['branch_norms']:
            for k,v in norms.items():
                assert math.isfinite(v)
                signal[k]+=int(v>0)
        for a in z['cost']:
            assert a['preemptions']==0, ('KV preemption or missing telemetry',a['tag'])
    elapsed=sum(sum(z['timing'][0].values()) for z in rows[1:])
    qph=3600*8*(len(rows)-1)/elapsed
    peak=max(z['peak_gib'] for z in rows)
    summary=dict(round=st['step'],questions=st['q'],qph=qph,peak=peak,signal=signal,
                 mixed=sum(z['mixed'] for z in rows),valid=sum(z['detail']['valid'] for z in rows))
    print('SOC_METRICS',summary,flush=True)
    if min(signal.values())>0 and summary['mixed']>=2 and summary['valid']>0 and len(rows)>=3 and peak<24 and qph>=120:
        save(root/'PASS',summary)
        return True
    return False
