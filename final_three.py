"""F3 candidate policies. All start from the original F2 base, without a shared prefix."""
import math

ARMS = ('F3P1','F3P2','F3P3','F3P4')
CYCLE, OPEN, BETA = 40, 4, 0.2

def config(arm, bench, size):
    assert arm in ARMS
    assert (bench,size)==(('erdos',4) if arm=='F3P4' else ('crux',4))
    return dict(parent='F2', intervention=dict(F3P1='periodic_freeze', F3P2='periodic_kl',
                F3P3='operation_transfer', F3P4='graph_edit')[arm],
                cycle=CYCLE if arm in ARMS[:2] else None, open_rounds=OPEN if arm in ARMS[:2] else None,
                stage_beta=BETA if arm=='F3P2' else 0.)

def active(arm, step):
    return True, arm!='F3P1' or (step-1)%CYCLE<OPEN, True

def prepare(b, completed, ref, device='cuda'):
    # Only called for P2. Never re-anchor a resumed protection interval.
    offset=completed%CYCLE
    if offset<OPEN:
        for key in ('stage_anchor','stage_beta'):
            if hasattr(b,key):
                delattr(b,key)
        return None
    if offset==OPEN:
        ref=b.adapter_state()
    assert ref is not None and ref.keys()==b.params.keys()
    if offset==OPEN or not hasattr(b,'stage_anchor'):
        b.stage_anchor={k:v.to(device) for k,v in ref.items()}
    b.stage_beta=BETA
    return ref

def check(rows,arm):
    kls=[]
    for step,row in enumerate(rows,1):
        b=row['ranks'][0]['updates'][1]
        locked=not active(arm,step)[1]
        assert bool(b.get('frozen'))==locked
        if locked:
            assert b['norm']==0 and not b['roles']
            if (step-1)%CYCLE==OPEN:
                assert row['h_frozen']['1']
        kl=b['local'].get('stage_kl')
        enabled=arm=='F3P2' and (step-1)%CYCLE>=OPEN
        assert (kl is not None)==enabled
        assert row['b_stage_beta']==(BETA if enabled else 0.)
        if enabled:
            assert math.isfinite(kl) and kl>=-1e-6
            kls.append(kl)
        ch=row['channels']
        if arm=='F3P3':
            assert ch['transfer_cells']==36 and ch['self_cells']==12
        if arm=='F3P4':
            assert ch['graph_edit_draws']==96
    if arm=='F3P2' and len(rows)>=10:
        assert max(kls)>0 and any(z['ranks'][0]['updates'][1]['norm']>0 for z in rows[OPEN:])
    if arm=='F3P4' and len(rows)>=10:
        assert any(z['channels'].get('graph_edit_accepted') for z in rows)
    return dict(stage_kl_max=max(kls,default=0.), protected_rounds=len(kls))

def ops(obj):
    return {str(op[0] if isinstance(op,list) else op).split('(')[0] for op in obj['ops']}

def transfer(b):
    if not b['prior']:
        return 'Choose a new type-compatible operation yourself and compose it with the draft. Change the input so the operation affects the answer. '
    novel=sorted(ops(b['prior'][0]['obj'])-ops(b['draft']))
    hint='Consider '+', '.join(novel)+'. ' if novel else 'Reuse a dependency in a different position. '
    return ('Borrow one useful operation or dependency from the exercise you solved. '+hint+
            'Compose it with the draft, respecting types. Change the input so the borrowed step affects the answer. Do not copy the exercise. ')

def graph_prompt(b):
    d=b['draft']
    hint=('Adapt a structural idea from your attempt. ' if b['prior'] else 'Invent a structural change yourself. ')
    return (hint+'Edit the draft graph only. Keep its query, n and any queried node. Use 1-4 edits on distinct vertices within each edit, numbered 0 to '+str(d['n']-1)+
            '. ["add",u,v] joins, ["drop",u,v] removes, ["path",u,v,w] adds u-v-w, ["triangle",u,v,w] closes a triangle, ["move",u,v,w] replaces u-v by u-w. Change the graph. Return only {"edits":[...]}.')

def graph(d, data):
    if not isinstance(data,dict) or set(data)!={'edits'} or not isinstance(data['edits'],list) or not 1<=len(data['edits'])<=4:
        raise ValueError('edits')
    def edge(u,v):
        return tuple(sorted((u,v)))
    original={edge(*x) for x in d['edges']}
    edges=original.copy()
    for op in data['edits']:
        if not isinstance(op,list) or not op:
            raise ValueError('edit')
        name,*vs=op
        if (len(vs)!={'add':2,'drop':2,'path':3,'triangle':3,'move':3}.get(name)
            or not all(type(x)==int and 0<=x<d['n'] for x in vs) or len(set(vs))!=len(vs)):
            raise ValueError('endpoints')
        u,v=vs[:2]
        if name in ('drop','move'):
            edges.remove(edge(u,v))
        else:
            edges.add(edge(u,v))
        if name in ('path','triangle'):
            edges.add(edge(v,vs[2]))
        if name in ('triangle','move'):
            edges.add(edge(u,vs[2]))
    if edges==original:
        raise ValueError('unchanged graph')
    return dict(d,edges=[list(x) for x in sorted(edges)])
