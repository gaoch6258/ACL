"""F3. One staged proposer, identical paired inspiration protocol across four tasks."""
import seed_plan as sp
import math

ARMS = ('F3',)
CYCLE, OPEN, BETA = 40, 4, 0.2
TASKS = dict(crux='operation_transfer', erdos='graph_edit', knights='paired_names',
             omega6='rank_and_system_edits')

def config(arm, bench, size):
    assert arm in ARMS and size==4
    return dict(parent='F2', intervention='periodic_kl', revision=TASKS[bench],
                cycle=CYCLE, open_rounds=OPEN, stage_beta=BETA)

def prepare(b, completed, ref, device='cuda'):
    # Never re-anchor a resumed protection interval.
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

def check(rows,bench):
    kls=[]
    for step,row in enumerate(rows,1):
        b=row['ranks'][0]['updates'][1]
        assert not b.get('frozen')
        kl=b['local'].get('stage_kl')
        enabled=(step-1)%CYCLE>=OPEN
        assert (kl is not None)==(enabled and b['local']['tokens']>0)
        assert row['b_stage_beta']==(BETA if enabled else 0.)
        if kl is not None:
            assert math.isfinite(kl) and kl>=-1e-6
            kls.append(kl)
        ch=row['channels']
        if bench=='crux':
            assert ch['transfer_cells']==36 and ch['self_cells']==12
        if bench=='erdos':
            assert ch['graph_edit_draws']==96
        if bench=='knights':
            for g in row['sets']:
                if g['role']=='problem':
                    for t in g['items']:
                        assert t['name_seed']==name_seed(step,g['chain'],t['col'])
    if len(rows)>=10:
        assert kls and max(kls)>0 and any(z['ranks'][0]['updates'][1]['norm']>0 for z in rows[OPEN:])
        if bench=='erdos':
            assert any(z['channels'].get('graph_edit_accepted') for z in rows)
        if bench=='omega6':
            for family in ('rank','linear2'):
                assert any(z['channels'].get('f3_accepted_'+family) for z in rows)
    return dict(stage_kl_max=max(kls,default=0.), protected_rounds=len(kls))

def name_seed(step,chain,col):
    # The four paired revisions in a column share the same formatter RNG stream.
    return sp.stream(170000+step*16+chain*4+col)

def omega_prompt(band, target):
    import omega_edits as oe
    if band not in ('rank','linear2'):
        return oe.instruction(band,target)
    guide = ('Two invertible additions. For each four digits: odd first selects columns, even rows. '
             'Next two select target and source modulo dimension, advancing source if equal. Last digit minus 5 '
             '(use 1 for zero) sets multiplier. Mix both directions to disguise dependencies without changing rank.'
             if band=='rank' else
             'Odd first digit hides a right-hand side with auxiliary equations. '+oe.GUIDE[band]+
             ' For an even first digit use digits 2-3 for target and source equation, digit 4 odd to subtract '
             'or even to add. Digit 5 selects a variable. Last three digits modulo 101 minus 50 replace its '
             'solution value. Keep coefficients within -30..30.')
    return 'Edit the draft within class '+target+'. Return exactly eight digits. '+guide

def omega_edit(draft,text):
    import omega_edits as oe
    family,x=draft
    if family not in ('rank','linear2'):
        return oe.compile_edit(draft,text)
    if len(text)!=8 or not text.isascii() or not text.isdigit():
        raise ValueError('edit digits')
    d=list(map(int,text))
    if family=='rank':
        m=[list(row) for row in x]
        m=oe.combine(m,d[0]%2,*d[1:4])
        result=oe.combine(m,d[4]%2,*d[5:])
    elif d[0]%2:
        return oe.compile_edit(draft,text)
    else:
        m,sol=x
        m=oe.combine([list(row) for row in m],False,d[1],d[2],4 if d[3]%2 else 6)
        values=list(sol)
        values[d[4]%len(sol)]=int(text[5:])%101-50
        result=[m,values]
    if result==x:
        raise ValueError('unchanged draft')
    return result,None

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
    query=d['query']
    goal={'diameter':'Keep connected and change the longest shortest path.',
          'triangles':'Change triangles through node '+str(d.get('node'))+'.',
          'components':'Bridge components or split one by removing a bridge.'}[query]
    return (hint+goal+' Edit the draft graph only. Keep its query, n and any queried node. Use 1-4 edits on distinct vertices within each edit, numbered 0 to '+str(d['n']-1)+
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
