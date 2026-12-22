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
    for key, root in roots.items():
        bench, tag = key.replace("_set_", "_").replace("_warm_", "_").split("_")
        assert tag in ("ina", "window")
        scheme = "independent" if tag == "ina" else "window"
        root = Path(root)
        assert root.name == scheme
        d = root / "formal"
        trial = root / "trial"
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
        else:
            continue
        states[key] = state
    if states:
        stats["ina"] = states
    return stats
