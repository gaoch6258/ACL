"""Independent gates for eight macro-INA jobs. Require a real reload and live gradients."""
from pathlib import Path
import json, math, sys
from rsi.train.local_ckpt import sha, latest
from field_budget import BANDS


def check(d, bench, scheme):
    def read(name):
        return json.loads((d/name).read_text())
    cfg = read("config.json")["config"]
    model = (d.parents[3]/"model").resolve(strict=True).name
    tag = {"Qwen3-4B-Base":"scale", "Qwen3-8B-Base":"scale8"}[model]
    import omega_lineage
    import family
    arm = family.variant()
    if arm:
        assert bench in ("erdos","omega6") and scheme in ("window","independent")
        tag = "family-"+arm
        meta = read("config.json")
        assert meta["family_arm"] == arm and meta["eval_max_seqs"] == 24
        assert all(sha(Path(f)) == digest for f,digest in meta["sources"].items())
    assert cfg["name"] == f"{tag}-{bench}-{scheme}-trial"
    assert Path(cfg["policy"]["model"]).name == model
    ck = d/"ckpt"
    name = latest(ck)
    assert sha(ck/name) == (ck/(name+".sha256")).read_text()
    n = int(name[6:12])
    resume = read("resume.json")
    assert n >= 2 and 0 < resume["round"] < n and len(set(resume["digests"])) == 3
    window = scheme == "window"
    rows = [read(f"rounds/round-{i:06d}.json") for i in range(1,n+1)]
    evals = [json.loads(s) for s in (d/"evals.jsonl").read_text().splitlines()]
    assert evals[0]["questions"] == 0 and evals[-1]["round"] == n
    assert set(evals[-1]["agents"]) == set("ABC")
    if bench == "omega6":
        from omega_coverage import SLOTS
        assert n >= 6 and {x["band"] for x in rows} == set(SLOTS)
        for z in rows:
            groups = len(z["sets"])
            for slot in (*SLOTS[z["band"]], "open"):
                assert z["channels"]["slot_"+slot] == groups
                if slot != "open":
                    assert z["coverage"][slot] >= groups
    signal = [[0.,0.] for _ in range(3)]
    seconds = 0.
    for r,z in enumerate(rows, 1):
        assert z["questions"] == (27*(2*r-1) if window else 60*r)
        assert z["solver_samples"] == 8*z["unique"]
        bands = BANDS[bench]
        assert z["band"] == json.loads(json.dumps(bands[(r-1)%len(bands)]))
        assert len(z["future"]) == (24 if window and r>1 else 12)
        assert all(map(math.isfinite,z["future"]))
        a = z["ranks"][0]
        seconds += a["sec"]
        for pair,update in zip(signal,a["updates"],strict=True):
            assert math.isfinite(update["norm"])
            for j,role in enumerate(("problem","answer")):
                v = update["roles"].get(role,0)
                assert math.isfinite(v)
                pair[j] += v
    futures = sum(x!=0 for z in rows for x in z["future"])
    qph = rows[-1]["questions"]*3600/seconds
    print("INA_TRIAL",bench,scheme,n,round(qph,2),signal,futures,flush=True)
    if arm:
        period=len(BANDS[bench])
        assert n==period+1 and resume["round"]==period and all(z["train_preemptions"]==0 for z in rows)
        assert all(z["eval_max_seqs"]==24 and z["eval_preemptions"]==0 for z in evals)
        assert all(z["ranks"][0]["sec"] > 0 and z["mixed"]>0 for z in rows)
        assert all(v["norm"]>0 and set(v["roles"])=={"problem","answer"}
                   for z in rows for v in z["ranks"][0]["updates"])
        (family.validate if window else family.validate_independent)(rows,arm)
        import os
        ref=float(os.environ["INA_REFERENCE_QPH"])
        assert math.isfinite(ref) and ref>0 and qph>=0.8*ref,("below 80% of reference",qph,ref)
        assert all(len(z["ranks"][0]["updates"])==3 for z in rows)
        assert all(z["train_max_seqs"]>=24 for z in evals)
    assert min(map(min,signal)) > 0 and futures > 0 and math.isfinite(qph) and qph>0


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run checks without -O")
    check(Path(sys.argv[1]),*sys.argv[2:])
