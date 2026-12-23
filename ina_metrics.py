"""Read-only numerical snapshot. Include this module in the host-side collector.
Call append_ina(stats, {"crux_ina": "/path/to/independent", ...}) before emitting JSON.
Only formal output contributes progress. Trial detection never reads trial questions.
"""

import json
import re
import time
from pathlib import Path


def _processes():
    active = set()
    for pid in Path("/proc").glob("[0-9]*"):
        try:
            argv = (
                (pid / "cmdline")
                .read_bytes()
                .decode(errors="replace")
                .strip("\0")
                .split("\0")
            )
            if "rsi.train.run" in argv and "env.options.field_a=true" in argv and "--out" in argv:
                active.add(Path(argv[argv.index("--out")+1]).resolve())
            if (
                len(argv) >= 5
                and Path(argv[-4]).name in ("ina_run.py", "set_run.py")
                and argv[-3] in ("formal", "trial")
            ):
                path = Path(argv[-1])
                if not path.is_absolute():
                    path = (pid / "cwd").resolve() / path
                active.add(path.resolve())
        except (OSError, ValueError, RuntimeError):
            continue
    return active


def _formal(d, bench, scheme, now):
    ns = {
        "knights": {"test": 500},
        "crux": {"test": 800},
        "erdos": {"test": 296},
        "trip": {"test": 1600},
        "fill": {"test": 1200},
        "omega6": {"test_in": 600, "test_out": 300},
    }[bench]
    total = 29997 if scheme == "window" else 30000
    files = sorted((d / "rounds").glob("round-*.json"))
    if not files or not (d / "evals.jsonl").is_file():
        return None
    meta = json.loads((d / "config.json").read_text())["config"]
    assert meta["env"]["name"] == bench and meta["run"]["question_budget"] == total
    assert meta["run"]["eval_limit"] == 0 and meta["name"].endswith(
        "-" + scheme + "-formal"
    )

    def read(p):
        return json.loads(p.read_bytes())

    z = read(files[-1])
    q = z["questions"]
    end = int(files[-1].stat().st_mtime)
    start = files[0]
    for p in reversed(files):
        start = p
        if p.stat().st_mtime <= now - 3600:
            break
    inc = q - read(start)["questions"]
    seconds = max(0, now - int(start.stat().st_mtime))
    hist = {k: [] for k in ns}
    for line in (d / "evals.jsonl").read_text().splitlines():
        rec = json.loads(line)
        if rec["questions"] > q:
            continue
        for split, n in ns.items():
            rows = [rec["agents"][a] for a in "ABC"]
            if split != "test":
                rows = [v[split] for v in rows]
            assert all(v["total"] == n and 0 <= v["correct"] <= n for v in rows)
            hist[split].append([rec["questions"], sum(v["correct"] for v in rows)])
    path = d / "ckpt/LATEST"
    latest = (
        int(re.fullmatch(r"round-(\d+)\.pt", path.read_text().strip())[1])
        if path.exists()
        else None
    )
    return [
        z["round"],
        q,
        end,
        inc,
        seconds,
        latest,
        None,
        int((d / "DONE").is_file()),
        *hist.values(),
    ]


def append_ina(stats, roots):
    active = _processes()
    states = {}
    now = int(time.time())
    h = str(stats["host"])
    keys = {
        "62920116": ["knights", "erdos", "crux", "trip"],
        "63490558": ["omega6", "fill"],
    }[h]
    runs = Path("/data/ningkong/gch") / ("ina-set-" + h) / "runs"
    roots = dict(roots)
    for b in keys:
        for tag, scheme in [("ina", "independent"), ("window", "window")]:
            roots[b + "_set_" + tag] = runs / b / scheme
    if h == "63490558":
        roots["fill_warm_ina"] = runs / "p0" / "fill" / "independent"
    else:
        trip = runs / "p0" / "trip" / "independent"
        if (trip / "formal/rounds/round-000019.json").is_file():
            roots["trip_set_ina"] = trip
    if h in ("62920116","63490558"):
        model_tag = "q3base" if h=="62920116" else "q38base"
        scale = Path("/data/ningkong/gch") / ("scale-ina-"+model_tag+"-"+h) / "runs"
        for b in ("knights", "crux", "erdos", "omega6"):
            for tag, scheme in [("ina","independent"), ("window","window")]:
                roots[b + "_scale_" + tag] = scale / b / scheme
    for key, root in roots.items():
        bench, tag = key.replace("_scale_", "_").replace("_set_", "_").replace("_warm_", "_").split("_")
        assert tag in ("ina", "window")
        scheme = "independent" if tag == "ina" else "window"
        root = Path(root)
        assert root.name == scheme
        d = root / "formal"
        trial = root / "trial"
        if "_scale_" in key:
            expected = 2*("knights","crux","erdos","omega6").index(bench) + int(scheme == "window")
            for p in (trial,d):
                if (p/"gpu").exists():
                    assert int((p/"gpu").read_text().split()[0]) == expected
            if (d/"config.json").exists():
                cfg = json.loads((d/"config.json").read_text())["config"]
                assert Path(cfg["policy"]["model"]).name == ("Qwen3-4B-Base" if h=="62920116" else "Qwen3-8B-Base")
        row = _formal(d, bench, scheme, now)
        if row:
            stats["runs"][key] = row
        if (d / "DONE").is_file() and row:
            state = 5
        elif d.resolve() in active:
            state = 3 if row else 2
        elif trial.resolve() in active:
            state = 1
        elif row or (d / "config.json").exists():
            state = 4
        elif (trial / "config.json").exists():
            state = 6
        elif "_scale_" in key and (root / "WAITING_MODEL").exists():
            state = 7
        else:
            continue
        states[key] = state
    if h=="63490558":
        for suffix,tag in (("field","q3"),("base_field","q3base")):
            for gpu,bench in enumerate(("knights","crux","erdos","omega6"),4):
                run=Path("/data/ningkong/gch")/("fieldA-"+tag+"-63490558")/"runs"/bench
                d=run/"formal"
                key=bench+"_"+suffix
                if not (d/"config.json").exists():
                    if (run/"trial").resolve() in active:
                        states[key]=1
                    continue
                try:
                    assert int((d/"gpu").read_text().split()[0])==gpu
                    row=field_row(d,bench,now,tag)
                except (OSError,ValueError,AssertionError,KeyError):
                    row=None
                if row:
                    stats["runs"][key]=row
                    states[key]=5 if row[7] else 3 if d.resolve() in active else 4
                else:
                    states[key]=2 if d.resolve() in active else 4
    if states:
        stats["ina"] = states
    return stats


def field_row(d,bench,now,tag="q3"):
    cfg=json.loads((d/"config.json").read_text())
    assert cfg["name"]=="field-a-"+tag+"-"+bench+"-s17"
    assert cfg["run"]["question_budget"]==30000 and cfg["run"]["eval_limit"]==0
    assert cfg["env"]["options"]["field_a"] and Path(cfg["policy"]["model"]).name=={"q3base":"Qwen3-4B-Base","q3":"Qwen3-4B"}[tag]
    files=sorted((d/"rounds").glob("round-*.json"))
    if not files:
        return None
    z=json.loads(files[-1].read_bytes())
    q=z["questions"]
    end=int(files[-1].stat().st_mtime)
    for first in reversed(files):
        if first.stat().st_mtime<=now-3600:
            break
    inc=q-json.loads(first.read_bytes())["questions"]
    secs=max(0,now-int(first.stat().st_mtime))
    sizes={"test_in":600,"test_out":300} if bench=="omega6" else {"test":{"knights":500,"crux":800,"erdos":296}[bench]}
    hist={k:[] for k in sizes}
    for f in sorted((d/"evaluated").glob("q*.done")):
        at=int(f.stem[1:])
        if at>q:
            continue
        data=json.loads(f.read_bytes())
        for split,n in sizes.items():
            assert data[split]["total"]==n
            hist[split].append([at,data[split]["correct"]])
    assert all(points and points[0][0]==0 for points in hist.values())
    ck=d/"ckpt/LATEST"
    latest=int(ck.read_text().strip().split("-")[1].split(".")[0]) if ck.exists() else None
    return [z["round"],q,end,inc,secs,latest,None,int((d/"DONE").exists()),*hist.values()]
