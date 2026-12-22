"""Read completed INA round JSON on CPU. Print numeric aggregates only.
Run from the corresponding source root with Python -B, passing the formal dirs.
"""

import json, math, sys, statistics as st
from pathlib import Path
from collections import Counter
from functools import lru_cache
from itertools import combinations
from set_env import signature, sims, SEED
from set_prompts import CR, MATH

EPS = 1e-8


def avg(xs):
    return sum(xs) / max(1, len(xs))


def quant(xs, q):
    if not xs:
        return 0
    a = sorted(xs)
    x = (len(a) - 1) * q
    j = int(x)
    return a[j] + (x - j) * (a[min(j + 1, len(a) - 1)] - a[j])


def rounded(o):
    if isinstance(o, list):
        return list(map(rounded, o))
    if isinstance(o, dict):
        return {k: rounded(v) for k, v in o.items()}
    return round(o, 6) if isinstance(o, float) else o


def standard(vals):
    m = avg(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    return [(v - m) / (sd + 1e-4) if sd > 1e-9 else 0.0 for v in vals]


def counts(xs):
    return [
        len(xs),
        sum(x > EPS for x in xs),
        sum(x < -EPS for x in xs),
        avg(xs),
        st.pstdev(xs) if xs else 0,
        *[quant(xs, q) for q in (0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)],
        avg(list(map(abs, xs))),
    ]


def audit(d, limit=None):
    b = d.parents[1].name
    scheme = d.parent.name
    win = scheme == "window"
    assert b in SEED and scheme in ("window", "independent") and d.name == "formal"
    rows = sorted((d / "rounds").glob("round-*.json"))
    rows = rows[:limit]
    assert rows and (limit is None or len(rows) == limit)

    @lru_cache(None)
    def packed(key):
        o = json.loads(key)
        return dict(obj=o, sig=signature(b, o))

    def pack(o):
        return packed(json.dumps(o, sort_keys=True))

    def eq(u, v):
        return u["sig"][2] == v["sig"][2] and sims(b, u, v)[2]

    def utility(g):
        return avg([x["reward"] for x in g["items"]])

    def qval(g):
        return avg([x["q"] for x in g["items"]])

    def dupcost(g):
        return avg([(0.6 + x["q"]) if x["copy"] else 0.0 for x in g["items"]])

    def inc(c, **kw):
        c.update(kw)

    total = Counter()
    ca = Counter()
    prev = set()
    prevShape = set()
    buckets = {}
    hist = []
    delayed = []
    qdel = []
    copydel = []
    first = []
    last = []
    roundmeans = []
    nside = max(1, len(rows) // 3)
    for r, f in enumerate(rows, 1):
        z = json.loads(f.read_bytes())
        mode = z["mode"]
        assert (z["round"], z["questions"]) == (r, 27 * (2 * r - 1) if win else r * 60)
        sets = z["sets"]
        xmap = {(g["depth"], g["author"], g["slot"]): g for g in sets}

        ex = CR if b == "crux" else [[mode, MATH[mode]]] if b == "omega6" else [SEED[b]]
        examples = list(map(pack, ex))
        c = Counter()
        futs = []
        uf = []
        uniq = set()
        shapes = set()
        for g in sets:
            dep = g["depth"]
            parent = dep == 1
            h = [pack(y["obj"]) for y in g["refs"]]
            # Distinct input-prediction construction traces can share one solver key.
            i, j = g["author"], g["slot"]
            if parent:
                prior = [z["roots"][i][j]] if win else []
            elif win:
                prior = xmap[1, (i - 1) % 3, j]["items"]
            else:
                prior = [xmap[1, (i - 1) % 3, 0]["items"][j]]
            assert [q["key"] for q in prior] == g["prior"]
            par = [pack(q["obj"]) for q in prior]
            items = g["items"]
            m = g["invalid"]
            assert len(items) == 4
            vals = [x["reward"] for x in items]
            local = standard(vals + [-1.0] * m)
            only = standard(vals)
            # Per-sample coefficient exactly as in the training loss, before role normalization.
            w = 0.25 / (
                (4 + m)
                * sum(t["depth"] == dep and t["author"] == g["author"] for t in sets)
            )
            sigs = [pack(t["obj"]) for t in items]
            similarities = [sims(b, a, bb)[0] for a, bb in combinations(sigs, 2)]
            numshape = len({t["sig"][:2] for t in sigs})
            inc(
                c,
                groups=1,
                bad=m,
                anybad=m > 0,
                gt4=m >= 4,
                gt8=m >= 8,
                allcopy=all(t["copy"] for t in items),
                sim=sum(similarities),
                same=sum(s > 0.9999999 for s in similarities),
                shape=numshape,
                refs=4 * bool(h),
                firstOK=all(t["attempt"] == 0 for t in items),
                badmass=sum(map(abs, local[4:])) * w,
            )
            dk = (
                "d" + str(dep),
                "withref" if h else "noref",
                "b0" if not m else "b1" if m < 4 else "b4" if m < 8 else "b8",
            )
            for k in dk:
                inc(buckets.setdefault(k, Counter()), groups=1, bad=m)
            for j, (x, t) in enumerate(zip(items, sigs)):
                sig = t["sig"]
                iden = (mode, sig[2])
                shape = (mode, sig[:2])
                uniq.add(iden)
                shapes.add(shape)
                cp = x["copy"]
                dup = x["dup"]
                src = (
                    tuple(any(eq(t, v) for v in vs) for vs in [h, par, examples])
                    if cp
                    else (False, False, False)
                )
                ref, pr, exm = src
                al = local[j]
                av = x["adv"]
                ao = only[j]
                fut = 0.0
                if parent:
                    k = (g["author"] + 1) % 3
                    slot = g["slot"]
                    base = xmap[1, k, slot]
                    new = xmap[2, k, slot if win else j]
                    fut = utility(new) - utility(base)
                    futs.append(fut)
                    if not win or j == 0:
                        qq = qval(new) - qval(base)
                        dc = dupcost(base) - dupcost(new)
                        delayed.append(fut)
                        uf.append(fut)
                        qdel.append(qq)
                        copydel.append(dc)
                        if r <= nside:
                            first.append(fut)
                        if r > len(rows) - nside:
                            last.append(fut)
                        inc(
                            c,
                            tests=1,
                            pos=fut > EPS,
                            neg=fut < -EPS,
                            sdf=fut,
                            absdf=abs(fut),
                            qdiff=qq,
                            dc=dc,
                            baseline=utility(base),
                            treated=utility(new),
                            qopp=qq * fut < -EPS,
                            qflat=abs(qq) < EPS and abs(fut) > EPS,
                            purecopy=abs(fut) > EPS and abs(fut - dc) < EPS,
                            dcflip=(fut - dc) * fut < -EPS,
                        )
                assert (
                    abs(av - al - fut) < 1e-6
                    and abs(x["q"] - x["hits"] * (8 - x["hits"]) / 16) < 1e-8
                )
                if cp:
                    assert abs(x["reward"] + 0.5) < 1e-8 and ao <= EPS
                mix = 0 < x["hits"] < 8
                ca.update(
                    {
                        "mask"
                        + str(int(dup) + 2 * int(ref) + 4 * int(pr) + 8 * int(exm)): 1
                    }
                    if cp
                    else {}
                )
                rec = dict(
                    n=1,
                    copy=cp,
                    dup=dup,
                    ref=ref,
                    par=pr,
                    example=exm,
                    anchor=any(src),
                    unmatched=cp and not (dup or any(src)),
                    alpos=cp and al > EPS,
                    avpos=cp and av > EPS,
                    cfpos=cp and ao + fut > EPS,
                    flipped=cp and av > EPS and ao + fut <= EPS,
                    rescued=cp and al > EPS and av <= EPS,
                    boosted=cp and al <= EPS and av > EPS,
                    mixed=mix,
                    good=mix and not cp,
                    hard=x["hits"] == 0,
                    easy=x["hits"] == 8,
                    nolearnpos=(not mix) and not cp and av > EPS,
                    plus=av > EPS,
                    refplus=ref and av > EPS,
                    explus=exm and av > EPS,
                    duplus=dup and av > EPS,
                    near=not cp and x["reference_similarity"] > 0.8,
                    earlier=iden in prev,
                    oldshape=shape in prevShape,
                    parent=parent,
                    pp=parent and cp,
                    ppos=parent and cp and av > EPS,
                    down=parent and al > EPS and av <= EPS,
                    up=parent and al <= EPS and av > EPS,
                    strictflip=parent and al * av < -EPS,
                    fromzero=parent and abs(al) <= EPS and abs(fut) > EPS,
                    posmass=w * max(av, 0),
                    poscopymass=w * max(av, 0) * cp,
                    absw=w * abs(av),
                    absfuture=w * abs(fut),
                    abslocal=w * abs(al),
                    positivegood=w * max(av, 0) * (mix and not cp),
                    badpush=w * max(av, 0) * (cp or not mix),
                    retry=x["attempt"] > 0,
                    late=x["attempt"] >= 3,
                    cut=x["truncated"],
                    qsum=x["q"],
                    rwsum=x["reward"],
                )
                c.update(rec)
                for k in dk:
                    buckets[k].update(rec)
        assert len(futs) == len(z["future"]) and all(
            abs(v - u) < 1e-7 for v, u in zip(futs, z["future"])
        )
        assert (c["copy"], c["dup"], c["bad"], c["n"] + c["bad"]) == (
            z["copies"],
            z["within_duplicates"],
            z["invalid"],
            z["proposals"],
        )
        assert c["n"] == (24 if r == 1 else 48) if win else c["n"] == 60
        # Keep a separate unmatched count if the log cannot identify a source.
        inc(
            c,
            unique=len(uniq),
            uniqshape=len(shapes),
            json=sum(
                v for k, v in z["reasons"].items() if k.startswith("JSONDecodeError")
            ),
            invalidproposal=sum(
                v for k, v in z["reasons"].items() if k.startswith("InvalidProposal")
            ),
        )
        prev.update(uniq)
        prevShape.update(shapes)
        total.update(c)
        roundmeans.append(avg(uf))
        hist.append(
            [
                c[k]
                for k in "bad copy dup ref alpos avpos flipped shape mixed good hard easy unique uniqshape earlier sdf tests pos neg late".split()
            ]
        )
    evals = []
    for line in (d / "evals.jsonl").read_text().splitlines():
        x = json.loads(line)
        if x["questions"] <= z["questions"]:
            met = x["mean_accuracy"]
            evals.append(
                [
                    x["questions"],
                    *(
                        [met]
                        if type(met) != dict
                        else [met["test_in"], met["test_out"]]
                    ),
                ]
            )
    obj = dict(
        b=b,
        w=int(win),
        r=len(rows),
        t=int(rows[-1].stat().st_mtime),
        q=z["questions"],
        x=total,
        h=hist,
        src=ca,
        f=counts(delayed),
        fq=counts(qdel),
        fc=counts(copydel),
        f0=counts(first),
        f1=counts(last),
        fr=counts(roundmeans),
        sub={
            k: [
                v[n]
                for n in "groups bad n copy dup ref alpos avpos flipped mixed good hard easy plus posmass poscopymass".split()
            ]
            for k, v in buckets.items()
        },
        ev=evals,
    )
    print(
        "SETDIAG1 " + json.dumps(rounded(obj), separators=(",", ":"), allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        name, _, lim = arg.partition(":")
        audit(Path(name), int(lim) if lim else None)
