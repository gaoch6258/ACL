"""F2 and the matched no-delayed-credit control. Only prior training outcomes are retained."""
import random

import final_four as f4
import final_three as f3

ARMS = ('F2', 'F2ND') + f3.ARMS + f4.ARMS

def remember(memory, topic, matrices, r):
    if not hasattr(memory, 'f2_cases'):
        memory.f2_cases = {}
    # One descendant per column, sampled independently of reward and origin.
    # A triangular prelude cannot be fed back as a bare linear-system draft.
    rng = random.Random(f"cases-17-{r}")
    pools = [None] * 3
    for k, matrix in enumerate(matrices):
        pool = []
        for col in range(4):
            cells = [row['items'][col] for row in matrix]
            candidates = [t for t in cells if not t.get('prelude_depth')]
            if not candidates:
                continue
            t = rng.choice(candidates)
            assert t['solver'] == 2 and t['col'] == col
            record = {x:t[x] for x in ('obj','key','sig','hits','truncated','target') if x in t}
            pool.append(dict(record, measured_at=r))
        pools[(k+1)%3] = pool
    memory.f2_cases[topic] = pools

def seed(memory, topic, batches, r):
    pools = getattr(memory,'f2_cases',{}).get(topic)
    if not pools:
        return
    rng = random.Random(f"columns-17-{r}")
    for b,pool in zip(batches,pools,strict=True):
        used = set()
        for t in rng.sample(pool,len(pool)):
            assert t['measured_at'] < r
            if t['key'] in used:
                continue
            used.add(t['key'])
            b['items'].append(t)
            if len(used)==2:
                break

def advice(t):
    return ("Student on this exact draft last time: %d/8 correct, %d/8 truncated. "
            "If mastered, add a reasoning dependency. If stuck, remove a dependency. "
            "If truncated, shorten the work. Preserve useful challenge when mixed. "
            "Change the problem, not just its wording.\n") % (t['hits'],t['truncated'])

def check_early(meta, rows, evaluations):
    """Verify both the treatment and the common no-delay path before continuing."""
    from field_budget import BANDS
    bench=meta['config']['env']['name']
    bands=BANDS[bench]
    slow=meta['arm'] in f4.ARMS
    assert meta['delayed']==(meta['arm'] not in ('F2ND','F4ND'))
    assert len(evaluations)==1
    scores=evaluations[0]['agents']['C']
    if bench=='omega6':
        assert scores['test_in']['total']==600 and scores['test_out']['total']==300
    else:
        assert scores['total']==dict(knights=500,crux=800,erdos=296)[bench]
    signals=0
    for i,row in enumerate(rows,1):
        ch=row['channels']
        assert row['h_active']==[True]*3 and row['cuda_peak_allocated']>0
        band=bands[(i-1)%len(bands)]
        assert row['band']==(list(band) if isinstance(band,tuple) else band)
        assert [x['groups'] for x in row['stream']]==[12,48]
        assert all(x['peak']==24 and x['tokens']>0 for x in row['stream'])
        if bench=='omega6':
            assert ch['edits_masked']==ch['edits_draws']==96
        elif slow and bench=='erdos':
            assert ch.get('vd_samples',0)==0
        else:
            assert ch['vd_samples']>0 and ch['vd_calls']>0
        a=[t for g in row['sets'] if g['role']=='inspire' for t in g['items']]
        assert len(a)==12
        if meta['arm'] in f4.SCALES:
            weight = f4.SCALES[meta['arm']]
            assert meta['f4']['future_multiplier']==weight
            for batch in row['sets']:
                if batch['role']!='inspire': continue
                items=batch['items']
                ds=[t['future'] for t in items]
                live=max(ds)-min(ds)>1e-9
                for t in items:
                    expected=-.5 if t['copy'] else weight*(t['future']/t['future_scale'] if live else 0.)
                    assert t['adv']==expected
        for t in a:
            assert abs(t['future']-(t['treated']-t['control']))<1e-8
            if not meta['delayed']:
                assert t['adv']==(-.5 if t['copy'] else 0.)
            signals+=int(not t['copy'] and t['adv']!=0)
        edits=[(g['chain'],t) for g in row['sets'] if g['role']=='problem' for t in g['items']]
        assert len(edits)==48
        for k in range(3):
            for col in range(4):
                xs=[t for j,t in edits if k==j and t['col']==col]
                assert len(xs)==4 and sum(t['self_edit'] for t in xs)==1
                assert len({(x['draft_key'],x['draft_source_round']) for x in xs})==1
        local=sum(int(t['draft_source_round']>0) for k,t in edits)
        assert ch.get('local_feedback_cells',0)==(0 if slow else local)
        if slow:
            assert row['f4']['update_b'] and not ch.get('feedback_cells')
            if bench=='knights':
                from final_three import name_seed
                assert all(t['name_seed']==name_seed(i,k,t['col']) for k,t in edits)
                if i>len(bands):assert 0<local<=24
            else:assert not local
            continue
        if i<=len(bands):
            assert not local and not ch.get('feedback_cells')
        else:
            assert 0<local<=24 and ch['feedback_cells']==48
            assert ch['feedback_source_round']==i-len(bands)
            assert all(t['draft_source_round'] in (0,i-len(bands)) for k,t in edits)
    assert signals or not meta['delayed']
    assert sum(r['channels']['h_complete_mixed'] for r in rows)>0
    return dict(groups=60*len(rows),sources=meta['sources'],mode=meta['sampling'],
                delayed_samples=signals,local_cells=sum(r['channels'].get('local_feedback_cells',0) for r in rows))
