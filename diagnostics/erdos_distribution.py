"""Fixed-partner Erdős distribution audit. Only A varies. Disjoint diagnostic seeds."""
import os, sys, json, time, math, statistics, itertools
from pathlib import Path
from unittest.mock import patch
from inspiration import Tape,block,digest,nc,load_pin,sha,from_dict
from endpoint import score,compare

def features(obj):
    import networkx as nx
    g=nx.Graph()
    g.add_nodes_from(range(obj['n']))
    g.add_edges_from(obj['edges'])
    deg=sorted(d for _,d in g.degree())
    v=obj.get('node')
    return dict(nodes=len(g),edges=g.size(),density=nx.density(g),
                components=nx.number_connected_components(g),triangles=sum(nx.triangles(g).values())//3,
                bridges=sum(1 for _ in nx.bridges(g)),clustering=nx.average_clustering(g),
                diameter=max(nx.diameter(g.subgraph(c)) for c in nx.connected_components(g)),
                degree_sd=statistics.pstdev(deg),degree_max=max(deg),degree=deg,
                target_degree=g.degree(v) if v in g else None)

def measure(z):
    rows=[]
    ss=z['stats']['sets']
    for group in ss:
        if group['role']!='problem':continue
        a=next(g['items'][group['row']] for g in ss if g['chain']==group['chain'] and g['role']=='inspire')
        for t in group['items']:
            row=dict(chain=group['chain'],row=group['row'],col=t['col'],condition='self' if t['self_edit'] else 'inspired',
                    key=t['key'],draft=t['draft_key'],source=None if t['self_edit'] else a['key'],
                    held_mixed=t['complete_mixed'],hits=t['hits'],Q=t['utility'],copy=t['copy'],
                    trunc=t['truncated'],**features(t['obj']))
            rows.append(row)
    assert len(rows)==48
    for k,c in itertools.product(range(3),range(4)):
        group=[x for x in rows if x['chain']==k and x['col']==c]
        assert len(group)==4 and sum(x['condition']=='self' for x in group)==1
        assert len({str(x['draft']) for x in group})==1
    return rows

def main(pins,out,replicas):
    import native_run as nr, torch
    from importlib.metadata import version
    assert __debug__ and os.environ['INA_H_SAMPLING']=='E3' and os.environ['INA_ERDOS_40G']=='1'
    assert os.environ['VLLM_USE_V1']=='0' and os.environ['INA_NATIVE']=='1'
    assert torch.cuda.device_count()==1 and str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')==os.environ['INA_EXPECTED_UUID'].lower().removeprefix('gpu-')
    assert version('vllm')=='0.8.5.post1' and version('transformers')=='4.51.1'
    def load(a,r):
        s,p=load_pin(pins/a/f'r{r}')
        assert (p['arm'],p['round'],p['bench'],p['mode'])==(a,r,'erdos','E3')
        return s,p
    base,anchor=load('H0F',100)
    cfg=from_dict(base['meta']['config'])
    cache=Path(os.environ['RSI_NODE_CACHE'])
    cfg.policy.model=str((cache/'models'/'Qwen3-4B-Base').resolve())
    data=cache/cfg.env.data_dir
    assert sha(data/'test.jsonl')=='4e4cba90d7d5fbb35bb6f3916a43a31363b134b04043fb09a274043fe0feb4e8'
    assert not cfg.policy.prefix_caching and len(base['memory'].h_feedback)==9
    e=nr.tasks.create('erdos',str(data))
    comm=nr.Comm()
    group=nr.actors(cfg)
    for i,b in enumerate(group):b.load_state(base['actors'][i]['adapter'],None)
    memory=base['memory']
    del base
    pol=nr.BasePolicy(cfg.policy,seed=17,learner=group[0])
    be=pol.backend
    be.omega_stream=False
    be.eos_ids=[151645,151643]
    cap=be.capacity
    assert cap['max_num_seqs']==24 and cap['blocks']==6400 and cap['blocks']*.98>=cap['required']
    assert e.solver_max_tokens==1024
    router=nr.Router(group,pol,comm)
    arms=[(0,'H0F')]+[(r,a) for r in (100,200,300) for a in ('H0F','H5')]
    ids={}; candidates={}
    for r,a in arms+[(0,'H5')]:
        st,p=load(a,r)
        assert p['zero']==anchor['zero']
        ids[f'{a}-{r}']=dict(sha=p['sha256'],A=st['digests'][0])
        candidates[r,a]=st['actors'][0]['adapter']
        del st
    assert ids['H0F-0']['A']==ids['H5-0']['A']
    out.mkdir(parents=True,exist_ok=True)
    meta=dict(anchor=anchor['sha256'],candidates=ids,backend='native-v0',cap=cap,solver_draws=8,
              replicas=replicas,sources={f:sha(Path(__file__).with_name(f)) for f in ('erdos_distribution.py','inspiration.py','endpoint.py')})
    def read(p):return json.loads(p.read_bytes())
    if (out/'config.json').exists():assert read(out/'config.json')==meta
    else:nr.atomic(out/'config.json',meta)
    print('DIST_READY',cap,flush=True)
    original=nc.cycle
    def paired(*args):
        assert args[-1]=='H1'
        return original(*args[:-1],'H5')
    times=[]; files={}; serial=0
    with patch.object(nc,'cycle',paired):
        for r in range(101008,101008+9*replicas):
            ctrl=None; ref=None; prev=None
            order=arms if r%2 else arms[:1]+[(j,k) for j in (100,200,300) for k in ('H5','H0F')]
            for t,a in order:
                serial+=1
                path=out/'blocks'/f'{r}-{a}-{t}.json'
                fixed=out/'controls'/f'{r}.json'
                if ctrl is None and fixed.exists():ctrl=read(fixed)
                if not path.exists():
                    tic=time.monotonic()
                    group[0].load_state(candidates[t,a],None)
                    router.publish(serial)
                    def run(tape):
                        z=block(pol,e,comm,router.select,memory,r,tape)
                        assert z['stats']['solver_samples']==480 and z['stats']['unique']==60
                        assert z['stats']['channels']['feedback_cells']==48 and z['stats']['channels']['vd_calls']>0
                        assert be.check_preemption()==0
                        return z
                    z,ctrl=score(run,ctrl)
                    if not fixed.exists():nr.atomic(fixed,ctrl)
                    z.update(features=measure(z),stage=t,arm=a,eval_pre=be.check_preemption(),seconds=time.monotonic()-tic)
                    if ref is not None:compare([ref,z])
                    nr.atomic(path,z)
                else:z=read(path)
                assert z['arm']==a and z['stage']==t and z['scoring_verified'] and digest(ctrl)==z['fixed_tape']
                if ref is None:ref=z
                compare([ref,z])
                files[path.name]=sha(path)
                times.append(z['seconds'])
                eta=statistics.fmean(times[-14:])*(len(arms)*9*replicas-serial)
                nr.atomic(out/'progress.json',dict(blocks=serial,target=len(arms)*9*replicas,updated=time.time(),
                    stage=t,arm=a,seconds=z['seconds'],mean=statistics.fmean(times),eta=eta,
                    pre=be.check_preemption(),verified=True,completed_bands=serial//len(arms)))
                print('DIST_OK',serial,t,a,round(z['seconds'],2),flush=True)
                if (out/'HOLD').exists():return
    nr.atomic(out/'complete.json',files)
    pol.close()
if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
    sys.stdout.flush()
    os._exit(0)
