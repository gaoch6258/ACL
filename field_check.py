"""Reject a formal start until trial data proves real updates, evaluation and continuation."""
import json, math, sys
from pathlib import Path
from field_budget import schedule, BANDS


def verify(folder, bench):
    cfg=json.loads((folder/"config.json").read_text())
    tag={"Qwen3-4B-Base":"q3base","Qwen3-8B-Base":"q38base"}[Path(cfg["policy"]["model"]).name]
    assert cfg["env"]["options"]["q3base"] and cfg["name"]==f"field-a-{tag}-{bench}-s17"
    assert cfg["env"]["options"]["field_a"] and cfg["env"]["name"]==bench
    assert cfg["policy"]["model"]==str((folder.parents[2]/"model").resolve())
    assert (folder/"evaluated/q000000.done").exists()
    last=(folder/"ckpt/LATEST").read_text().strip()
    n=int(last.split("-")[1].split(".")[0])
    assert n>=3 and (folder/"ckpt"/last).stat().st_size>100000
    assert (folder/"field_resume").is_file() and 0<int((folder/"field_resume").read_text())<n
    plan=schedule(bench)
    q=0
    stats=dict.fromkeys("mixed nonzero_proposer nonzero_solver actual_updates solver_samples".split(),0)
    draws=invalid=duplicates=0
    seconds=0
    for i in range(1,n+1):
        rec=json.loads((folder/f"rounds/round-{i:06}.json").read_text())
        expected=plan[4*(i-1):4*i]
        for r,(b,k) in zip(rec["field_counts"],expected,strict=True):
            assert r["accepted"]==k and r["band"]==json.loads(json.dumps(b))
            draws+=r["draws"]
            invalid+=r.get("invalid",0)
            duplicates+=r.get("duplicate",0)
            q+=k
        assert rec["questions"]==q and rec["solver_samples"]==8*rec["unique"]
        assert len(rec["grad_norms"])==4 and all(map(math.isfinite,rec["grad_norms"]))
        assert all(t["n"]==8 and t.get("n_direct",0)==4*int(0<t["hits"]<8) for t in rec["tasks"])
        for key in stats:
            stats[key]+=rec[key]
        seconds+=sum(rec["timing"][0].values())
    print(bench,dict(rounds=n,questions=q,attempted=draws,invalid=invalid,duplicates=duplicates,
                     qph=round(q*3600/max(seconds,0.001)),**stats),flush=True)
    assert n*4>=len(BANDS[bench]) and min(stats.values())>0
    assert stats["solver_samples"]==q*8


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run checks without -O")
    verify(Path(sys.argv[1]),sys.argv[2])
