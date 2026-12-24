"""Compare an INA trial against the identical initial round range, never the trained tail."""
import json, math, sys
from pathlib import Path

def reference(old,trial,bench,scheme):
    assert old.name=="formal" and old.parent.name==scheme and old.parent.parent.name==bench
    assert trial.name=="trial" and old.resolve()!=trial.resolve()
    read=lambda p:json.loads(p.read_text())
    cfg=[read(d/"config.json")["config"] for d in (old,trial)]
    assert Path(cfg[0]["policy"]["model"]).name==Path(cfg[1]["policy"]["model"]).name
    assert "family-" not in cfg[0]["name"] and cfg[1]["name"].startswith("family-")
    assert scheme in ("independent","window")
    n={"erdos":10,"omega6":7}[bench]
    seconds=0.
    q=0
    for r in range(1,n+1):
        x,y=[read(d/"rounds"/f"round-{r:06d}.json") for d in (old,trial)]
        expected=27*(2*r-1) if scheme=="window" else 60*r
        assert x["round"]==y["round"]==r and x["questions"]==y["questions"]==expected
        assert x["unique"]==y["unique"]==expected-q
        assert x["solver_samples"]==y["solver_samples"]==8*(expected-q)
        assert len(x["ranks"])==len(y["ranks"])==1
        assert len(x["ranks"][0]["updates"])==len(y["ranks"][0]["updates"])==3
        elapsed=x["ranks"][0]["sec"]
        assert math.isfinite(elapsed) and elapsed>0
        seconds+=elapsed
        q=expected
    model=Path(cfg[0]["policy"]["model"]).name
    size={"Qwen3-4B-Base":4,"Qwen3-8B-Base":8}[model]
    # Sanity check against the audited, rounded, end-to-end training rate.
    expected={(4,"erdos"):(926.59,751.60),(8,"erdos"):(802.39,678.67),
              (4,"omega6"):(621.19,480.40),(8,"omega6"):(518.81,377.53)}
    rate=3600*q/seconds
    assert abs(rate-expected[size,bench][int(scheme=="window")])<0.05
    return rate

if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks disabled")
    print(reference(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:]))
