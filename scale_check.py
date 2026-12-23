"""Gates for four follow-up studies. Require a real reload and live gradients."""
from pathlib import Path
import json, math, sys
from rsi.train.local_ckpt import sha, latest
from field_budget import BANDS
from ina_study import selected, verify_round
import hashlib


def check(d, bench, scheme):
    def read(name):
        return json.loads((d/name).read_text())
    meta=read("config.json")
    cfg=meta["config"]
    study=selected(bench,scheme)
    assert meta["study"]==study and "ina_study.py" in meta["sources"]
    for file,digest in meta["sources"].items():
        assert hashlib.sha256((Path(__file__).parent/file).read_bytes()).hexdigest()==digest
    model = (d.parents[3]/"model").resolve(strict=True).name
    tag = {"Qwen3-4B-Base":"scale", "Qwen3-8B-Base":"scale8"}[model]
    assert cfg["name"] == f"{tag}-{bench}-{scheme}-trial"
    assert Path(cfg["policy"]["model"]).name == model
    ck = d/"ckpt"
    name = latest(ck)
    assert sha(ck/name) == (ck/(name+".sha256")).read_text()
    n = int(name[6:12])
    assert n >= len(BANDS[bench])
    resume = read("resume.json")
    assert n >= 2 and 0 < resume["round"] < n and len(set(resume["digests"])) == 3
    window = scheme == "window"
    rows = [read(f"rounds/round-{i:06d}.json") for i in range(1,n+1)]
    evals = [json.loads(s) for s in (d/"evals.jsonl").read_text().splitlines()]
    assert evals[0]["questions"] == 0 and evals[-1]["round"] == n
    assert set(evals[-1]["agents"]) == set("ABC")
    signal = [[0.,0.] for _ in range(3)]
    seconds = 0.
    for r,z in enumerate(rows, 1):
        assert z["questions"] == (27*(2*r-1) if window else 60*r)
        assert z["solver_samples"] == 8*z["unique"]
        bands = BANDS[bench]
        assert z["band"] == json.loads(json.dumps(bands[(r-1)%len(bands)]))
        assert len(z["future"]) == (24 if window and r>1 else 12)
        assert all(map(math.isfinite,z["future"]))
        verify_round(z,study)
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
    assert min(map(min,signal)) > 0 and futures > 0 and math.isfinite(qph) and qph>0


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run checks without -O")
    check(Path(sys.argv[1]),*sys.argv[2:])
