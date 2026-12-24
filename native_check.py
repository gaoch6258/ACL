"""Read only evidence from this work directory. Never accept an old launch stamp."""
from pathlib import Path
import json,sys,os,math,hashlib
from rsi.train.local_ckpt import latest,sha

def load(p):
    return json.loads(p.read_text())

def verify(out,n):
    ck=out/"ckpt"
    local=Path(os.environ["RSI_NODE_CACHE"])/"ckpt"/(ck/"RUN_ID").read_text().strip()
    name=f"round-{n:06d}.pt"
    assert latest(ck)==latest(local)==name
    digest=(ck/(name+".sha256")).read_text()
    assert digest==sha(ck/name)==sha(local/name)
    return digest

def check(out,bench,arm):
    meta=load(out/"config.json")
    cfg=meta["config"]
    assert meta["arm"]==arm and cfg["env"]["name"]==bench
    assert cfg["run"]["eval_limit"]==32 and cfg["policy"]["prefix_caching"] is False
    for f,digest in meta["sources"].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest
    assert load(out/"resume.json")["questions"]==60
    assert load(out/"zero.json")
    cap=load(out/"capacity.json")
    assert cap["max_num_seqs"]==24 and cap["blocks"]*.98>=cap["required"]
    rows=[load(out/"rounds"/f"round-{n:06d}.json") for n in range(1,4)]
    roles=set()
    for i,row in enumerate(rows,1):
        assert row["questions"]==60*i and row["solver_samples"]==480 and row["arm"]==arm
        assert row["train_preemptions"]==0 and len(row["future"])==12
        assert row["distinct"]>=4
        for j,update in enumerate(row["ranks"][0]["updates"]):
            for role,norm in update["roles"].items():
                if meta["special"]:
                    assert role==("inspire","problem","answer")[j]
                assert math.isfinite(norm)
                if norm>0:
                    roles.add(role)
    assert roles=={"inspire","answer","problem"},roles
    evaluations=[json.loads(x) for x in (out/"evals.jsonl").read_text().splitlines()]
    assert [x["questions"] for x in evaluations]==[0,180]
    assert all(x["eval_preemptions"]==0 and x["eval_max_seqs"]==24 for x in evaluations)
    assert set(evaluations[-1]["agents"])==set("C" if meta["special"] else "ABC")
    total=sum(row["ranks"][0]["sec"] for row in rows)
    qph=180*3600/total
    # A cold-start lower bound. Include all proposal retries, probes and optimization.
    floor=dict(crux=360,knights=480,erdos=360,omega6=240)[bench]
    print("INA_THROUGHPUT",qph,floor,flush=True)
    assert math.isfinite(qph) and qph>=floor,(qph,floor)
    digest=verify(out,3)
    return dict(arm=arm,bench=bench,roles=sorted(roles),trial_qph=qph,min_qph=floor,
                trial_sha256=digest,capacity=cap,preemptions=0)

if __name__=="__main__":
    path,bench,arm=sys.argv[1:]
    assert __debug__
    d=Path(path)
    if d.name=="trial":
        report=check(d,bench,arm)
        print(json.dumps(report))
        (d/"PASS.json").write_text(json.dumps(report))
    elif d.name=="formal":
        assert load(d/"DONE")==dict(round=500,questions=30000)
        print(verify(d,500))
    else: raise ValueError(d)
