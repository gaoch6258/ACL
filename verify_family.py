import json, os, pickle, sys
from types import SimpleNamespace as NS
from set_cycle import cycle, initial, plan
from set_env import create,build
from set_memory import Memory
from field_budget import BANDS
from verify_omega_p0 import CPU
from family import validate,expand_graph,choose

def run(bench,arm,window):
    os.environ["INA_FAMILY"]=arm
    env=create(bench,None)
    p=CPU();p.json_body="invalid"
    memory=Memory()
    frontier=initial(env) if window else None
    history=[]
    for r in range(1,len(BANDS[bench])+2):
        if r==len(BANDS[bench])+1:
            memory,frontier=pickle.loads(pickle.dumps((memory,frontier)))
        samples,row=cycle(p,env,NS(world=1),r,lambda _:None,(29997 if window else 30000)-plan(window,r-1),frontier,memory,scoped=True)
        assert row["solver_samples"]==8*row["unique"]
        assert len(samples)==3 and all(abs(sum(t.weight for t in g)-1)<1e-6 for g in samples)
        frontier=row["next_frontier"]
        history.append(dict(row,round=r))
    from family import validate_independent
    (validate if window else validate_independent)(json.loads(json.dumps(history)),arm)
    print("SIMULATION_PASS",bench,arm,"window" if window else "independent",len(history),flush=True)
    return history

def checks():
    from math_variants import transform
    m=[[1,2],[3,4]]
    e=create("omega6",None)
    def gold(kind,data):return int(build(e,[kind,data],kind)["task"].gold)
    assert gold("factors",[1009,1013,1019,2])==1013
    assert gold("det",transform("det",["edit",0,[["r",0,1,2],["c",1,0,-3]]],[dict(obj=["det",m])]))==998
    assert gold("rank",transform("rank",["edit",m,[["entry",1,1,2]]],[]))==1
    for mode,extra in [("count",[]),("max",[]),("fixed",[2])]:
        pat="RRB?B?" if mode=="count" else "RRBRBB"
        assert gold("polygon",[mode,pat,*extra,"BR"])==gold("polygon",[mode,pat.translate(str.maketrans("RB","BR")),*extra])
    tasks=[dict(key=str(i),hits=h) for i,h in enumerate([0,8,3,5])]
    for seed in range(30):
        x,_=choose(tasks,"uniform",seed)
        y,t=choose(tasks,"feedback",seed)
        assert t=="boundary" and y[1]["hits"] in (3,5) and x[0]==y[0] and y[0]!=y[1]
    assert choose(tasks[:2],"feedback",1)[1]=="uniform"
    assert choose([dict(key="a",hits=1),dict(key="b",hits=6)],"feedback",1)[1]=="mixed"
    b=("components",4,10)
    old=expand_graph(dict(n=6,paths=[[0,1,2],[3,4,5]]),b,[])
    merged=expand_graph(dict(n=6,parent=0,add=[[2,3]]),b,[dict(obj=old)])
    e=create("erdos",None)
    assert [build(e,o,"erdos")["task"].gold for o in (old,merged)]==[2,1]
    for obj in (dict(n=6,edges=[[2,2]]),dict(n=6,edges=[[0,1],[1,0]]),dict(n=6,parent=0,add=[[1,2]])):
        try:expand_graph(obj,b,[dict(obj=old)])
        except ValueError:pass
        else:raise AssertionError(obj)
    dense=expand_graph(dict(n=10,node=0,cliques=[list(range(10))]),("triangles",4,10),[])
    assert build(e,dense,"erdos")["task"].gold==36
    assert build(e,expand_graph(dict(n=36,paths=[list(range(36))]),("diameter",21,36),[]),"erdos")["task"].gold==35

if __name__=="__main__":
    checks()
    for bench in sys.argv[1:] or ["erdos","omega6"]:
        for arm in ("uniform","feedback"):
            for window in (False,True):run(bench,arm,window)
