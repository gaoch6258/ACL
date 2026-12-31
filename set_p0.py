"""Explicit P0 lineage. Source runs are always opened read-only."""
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path

import torch


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def lineage(meta, bench, scheme):
    path = os.getenv("INA_GRPO_PATH")
    sha = os.getenv("INA_GRPO_SHA256")
    parent = os.getenv("INA_TRIP_SOURCE")
    if path or sha:
        assert bench == "fill" and path and sha and not parent
        assert len(sha) == 64 and int(sha, 16) >= 0
        meta["initialization"] = dict(kind="fixed_grpo", questions=1024, sha256=sha)
    if parent:
        assert (bench, scheme) == ("trip", "independent")
        p = Path(parent) / "ckpt" / "round-000018.pt"
        meta["continuation"] = dict(round=18, questions=1080, sha256=digest(p))
        return p


def initialize(group, names, sha):
    p = Path(os.environ["INA_GRPO_PATH"])
    if digest(p) != sha:
        raise ValueError("GRPO source digest mismatch")
    state = torch.load(p, map_location="cpu", weights_only=True)
    assert (state["questions"], state["round"]) == (1024, 32)
    a = state["adapter"]
    assert len(a) == 288 and len(group) == len(names) == 3
    assert len({id(b.opt) for b in group}) == 3
    assert len({v.data_ptr() for b in group for v in b.params.values()}) == 3 * len(a)
    assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in a.values())
    for b, name in zip(group, names, strict=True):
        keys = {k: k.replace(f".{name}.", ".default.") for k in b.params}
        assert set(keys.values()) == a.keys() and len(keys) == len(a) and not b.opt.state
        weights = {k: a[src] for k, src in keys.items()}
        assert all(v.shape == weights[k].shape and v.dtype == weights[k].dtype
                   for k, v in b.params.items())
        b.load_state(weights, None)
    return hashlib.sha256(b"".join(a[k].numpy().tobytes() for k in group[0].params)).hexdigest()


def restore_trip(p, meta, out):
    src = p.parent.parent
    assert src.resolve() != out.resolve()
    assert (p.parent / "LATEST").read_text().strip() == p.name
    assert digest(p) == meta["continuation"]["sha256"]
    state = torch.load(p, map_location="cpu", weights_only=False)
    old = json.loads((src / "config.json").read_text())
    assert old == state["meta"] and old["world"] == 1 and old["seeds"] == meta["seeds"]
    assert old["core_sha"] == "9fe12a1e56884c3955cb017a3d4e35a10cbffb76bd647b8e91c20f6a92f82197"
    cfg = copy.deepcopy(meta["config"])
    cfg["name"] = "set-trip-independent-formal"
    cfg["run"].update(eval_limit=0, save_every=12)
    assert old["config"] == cfg
    assert (state["round"], state["questions"], state["pending"]) == (18, 1080, False)
    assert state["frontier"] is None and state["memory"].data
    assert [x["questions"] for x in state["evals"]] == [0, 1080]
    (out / "rounds").mkdir(exist_ok=True)
    for i in range(1, 19):
        f = src / "rounds" / f"round-{i:06d}.json"
        assert json.loads(f.read_bytes())["questions"] == 60 * i
        shutil.copy2(f, out / "rounds" / f.name)
    return state
