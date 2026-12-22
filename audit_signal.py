"""Optional stdlib-only follow-up to audit_sets. Directory arguments end in formal:ROUND."""

from pathlib import Path
import math, json, sys
from collections import Counter


def norm(v):
    mu = sum(v) / len(v)
    sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
    return [(x - mu) / (sd + 1e-4) if sd > 1e-9 else 0 for x in v]


def analyze(arg):
    d, n = arg.rsplit(":", 1)
    n = int(n)
    d = Path(d)
    assert d.name == "formal"
    b = d.parents[1].name
    w = int(d.parent.name == "window")
    assert b in ("crux", "knights", "omega6", "erdos", "trip", "fill") and n > 0
    total = [[0.0] * 6 for _ in range(4)]
    late = [[0.0] * 6 for _ in range(4)]
    perf = []
    no_sig = 0
    nflip = 0
    for r in range(1, n + 1):
        z = json.loads((d / "rounds" / f"round-{r:06d}.json").read_text())
        f = iter(z["future"])
        counts = Counter((g["depth"], g["author"]) for g in z["sets"])
        for g in z["sets"]:
            xs = g["items"]
            a = [x["reward"] for x in xs]
            bad = g["invalid"]
            lv = norm(a + [-1] * bad)
            cf = norm(a)
            wt = 0.25 / ((4 + bad) * counts[g["depth"], g["author"]])
            for i, x in enumerate(xs):
                fut = next(f) if g["depth"] == 1 else 0
                adv = lv[i] + fut
                assert abs(adv - x["adv"]) < 1e-6
                k = (
                    0
                    if x["copy"]
                    else 1
                    if x["hits"] == 0
                    else 2
                    if x["hits"] == 8
                    else 3
                )
                pos = adv > 1e-8
                flip = pos and cf[i] + fut <= 1e-8
                for table in [total, late] if r > n - min(6, n // 2) else [total]:
                    for j, v in enumerate(
                        [
                            1,
                            pos,
                            flip,
                            max(adv, 0) * wt,
                            max(adv, 0) * wt * flip,
                            x["hits"] == 0,
                        ]
                    ):
                        table[k][j] += v
        assert next(f, None) is None
        updates = z["ranks"][0]["updates"]
        if r > n - min(6, n // 2):
            for u in updates:
                roles = u["roles"]
                perf.append(
                    [int(roles.get("answer", 0) > 0), int(roles.get("problem", 0) > 0)]
                )
            no_sig += int(z["mixed"] == 0)

    def fmt(t):
        return [
            [int(a), int(b), int(c), round(d, 7), round(e, 7), int(f)]
            for a, b, c, d, e, f in t
        ]

    print(
        "SETSIG1 "
        + json.dumps(
            [
                b,
                w,
                n,
                fmt(total),
                fmt(late),
                len(perf),
                sum(t[0] for t in perf),
                sum(t[1] for t in perf),
                no_sig,
            ],
            separators=(",", ":"),
        ),
        flush=True,
    )


for arg in sys.argv[1:]:
    analyze(arg)
