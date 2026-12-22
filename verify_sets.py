"""Deterministic offline integration and trusted local smoke checkpoint checks."""

import sys, random, pickle, json, math
from pathlib import Path
from set_env import SEED, SIZES, build, sims, mode_at, create
from set_cycle import cycle, plan, initial
from set_prompts import MATH, CR
from set_memory import Memory
from set_credit import credit
from rsi.core.comm import Comm
from rsi.core.config import load


class Fake:
    def render(self, s):
        return s if isinstance(s, str) else s[0]["content"]

    def encode(self, s):
        return list(s.encode())

    def decode(self, ids):
        return bytes(ids).decode(errors="ignore")

    def allowed(self, choice):
        return list(map(ord, choice.options))

    def generate(self, reqs):
        out = []
        for req in reqs:
            if req.n == 8 and "Teach a student" not in req.prompt:
                out.append([([65], "A", False)] * 8)
                continue

            def draw(k):
                o = self.obj
                if self.b == "crux":
                    o = CR[k]
                return json.dumps(o, separators=(",", ":"))

            s = "\n".join(draw(k) for k in range(4))
            if getattr(self, "exercise_retry", False):
                start = {
                    "omega6": '["' + self.obj[0] + '",' if self.b == "omega6" else "",
                    "knights": '[["',
                    "trip": '["',
                    "fill": '["',
                    "erdos": '{"n":',
                    "crux": '{"input":',
                }[self.b]
                s = draw(0)[len(start) :] if req.prompt.endswith(start) else "malformed"
            if self.b == "trip" and getattr(self, "exercise_retry", False):
                s = (
                    "BCA 324 C AC"
                    if req.prompt.endswith("Trip") and not self.force_code
                    else "malformed"
                )
            if req.choice:
                assert self.force_code and req.choice.length == 6
                s = "532444"
            out.append([(self.encode(s), s, False)] * req.n)
        return out


def check(data, extra):
    assert plan(True, 556) == 29997 and plan(False, 500) == 30000
    for b in SEED:
        cfg = load(f"configs/mt_o1_{b}.yaml")
        e = create(
            b,
            extra
            if b in ["trip", "fill"]
            else Path(data) / Path(cfg.env.data_dir).relative_to("data"),
        )
        assert all(len(e.holdout(k)) == n for k, n in SIZES[b].items())
        if b == "omega6":
            mem = Memory()
            for family, body in MATH.items():
                if family == "polygon":
                    continue
                wrapper = (
                    dict(coefficients=body[0], solution=body[1])
                    if family == "linear2"
                    else dict(data=body)
                )
                row = build(e, [family, wrapper], family)
                plain = build(e, [family, body], family)
                assert row["sig"] == plain["sig"] and row["key"] == plain["key"]
                sig = row["sig"]
                mem.add(family, sig[:2], (family, sig[2]), row["obj"], 4, 1)
                assert mem.refs(family, random.Random(17))[0]["obj"] == [family, body]
        p = Fake()
        p.b = b
        for w in (False, True):
            p.exercise_retry = w or b == "trip"
            f = initial(e) if w else None
            m = Memory()
            for r in range(1, 8):
                p.force_code = b == "trip" and not w and r % 2 == 0
                p.obj = (
                    [mode_at(e, r), MATH[mode_at(e, r)]] if b == "omega6" else SEED[b]
                )
                ss, x = cycle(
                    p,
                    e,
                    Comm(),
                    r,
                    lambda _: None,
                    (29997 if w else 30000) - plan(w, r - 1),
                    f,
                    m,
                )
                f = x["next_frontier"]
                assert (
                    len(x["sets"]) == (6 if r == 1 else 12)
                    if w
                    else len(x["sets"]) == 15
                )
                assert (
                    sum(z.role == "answer" for a in ss for z in a)
                    == x["solver_samples"]
                    == 8 * x["unique"]
                )
                assert all(abs(sum(z.weight for z in a) - 1) < 1e-6 for a in ss)
                assert all(len(y["items"]) == 4 for y in x["sets"])
                if not w and b == "trip":
                    assert all(y["invalid"] == (9 if p.force_code else 1) for y in x["sets"])
                    assert sum(bool(v.allowed_ids) for a in ss for v in a) == (60 if p.force_code else 0)
                    assert all(i["attempt"] == (3 if p.force_code else 1) for y in x["sets"] for i in y["items"])
                if w:
                    assert all(
                        y["invalid"] == (9 if b == "trip" else 5) for y in x["sets"]
                    )
                    assert all(
                        z["attempt"] == (3 if b == "trip" else 2)
                        for y in x["sets"]
                        for z in y["items"]
                    )
                assert all(z["copy"] for y in x["sets"] for z in y["items"])
                if r == 7:
                    assert all(y["refs"] for y in x["sets"])
                json.dumps(x, allow_nan=False)
                m = pickle.loads(pickle.dumps(m))
            print("PASS", b, w, len(m.data))
    rows = [
        dict(
            valid=True,
            copy=i == 1,
            hits=h,
            reference_similarity=0.0,
            neighbors=[(i ^ 1, 1.0)],
        )
        for i, h in enumerate((4, 1, 4, 0))
    ]
    credit("A3", rows)
    assert (
        abs(rows[0]["reward"] - 0.88125) < 1e-6
        and rows[1]["reward"] == -0.5
        and rows[2]["reward"] == 1.1
    )
    assert abs(sum(z["adv"] for z in rows)) < 1e-6


def verify_run(d):
    import torch, hashlib

    d = Path(d)
    ck = d / "ckpt"
    z = torch.load(
        ck / (ck / "LATEST").read_text().strip(), map_location="cpu", weights_only=False
    )
    r = z["round"]
    offset = z["meta"].get("continuation", {}).get("round", 0)
    assert len(set(z["digests"])) == 3
    w = "window" in z["meta"]["config"]["name"]
    assert z["questions"] == plan(w, r) and len(z["actors"]) == 3 and z["memory"].data
    assert z["version"] == r and r >= 1 and z["stale"] < 8
    for i, g in enumerate(z["actors"]):
        a = g["adapter"]
        assert (
            g["optimizer"]["state"]
            and hashlib.sha256(
                b"".join(v.numpy().tobytes() for v in a.values())
            ).hexdigest()
            == z["digests"][i]
        )
        assert all(torch.isfinite(v).all() for v in a.values())
        assert all(
            torch.isfinite(v).all()
            for s in g["optimizer"]["state"].values()
            for v in s.values()
            if torch.is_tensor(v)
        )
    rows = [
        json.loads((d / "rounds" / f"round-{k:06}.json").read_bytes())
        for k in range(offset + 1, r + 1)
    ]
    assert all(
        any(x["ranks"][0]["updates"][i]["norm"] > 0 for x in rows) for i in range(3)
    )
    assert sum(x["mixed"] for x in rows) > 0
    if r >= 2:
        assert any(y["refs"] for y in rows[-1]["sets"]) or rows[-1]["mode"] in [
            "factors",
            "rank",
            "linear2",
            "polygon",
            "det",
            "code_i",
            "code_f",
        ]
    print(
        "PASS",
        d,
        r,
        z["questions"],
        sum(x["mixed"] for x in rows),
        len(z["memory"].data),
        round(3600 * (z["questions"] - plan(w, offset)) / sum(x["ranks"][0]["sec"] for x in rows)),
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--checkpoint"]:
        verify_run(sys.argv[2])
    else:
        check(*(sys.argv[1:] or ["data", "data"]))
