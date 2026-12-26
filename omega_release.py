"""Verify real O trials and preserve the original checkpoint at the upgrade boundary."""
import hashlib
import json
import shutil
from pathlib import Path
from rsi.train.local_ckpt import atomic, latest, sha

OLD = "80c0f29113ede4914849c1a0bba1f7dd0fdb870b2844f9a1c88696e0ae6569e6"
BASE_QPH = dict(O1=236, O2=261, O3=319, O4=324, O5=254, O6=324, O7=285)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def validate_previous(old, meta):
    assert meta["arm"] in BASE_QPH and digest(old["sources"]) == OLD
    expected = dict(meta, sources=old["sources"], trial_required=False)
    del expected["rollout"], expected["edit_loss"]
    assert old == expected, "non-source training or evaluation setting changed"


def validate_pass(path, meta):
    report = json.loads((path/"PASS.json").read_text())
    trial = json.loads((path/"config.json").read_text())
    arm = meta["arm"]
    assert report["arm"] == arm and report["bench"] == "omega6"
    assert report["preemptions"] == 0 and report["trial_qph"] >= 1.10*BASE_QPH[arm]
    assert report["trial_meta"] == digest(trial)
    assert report["roles"] == ["answer","inspire","problem"]
    assert report["refills"] > 0 and report["capacity"]["max_num_seqs"] == 24
    assert trial["config"]["run"]["eval_limit"] == 32
    assert trial["config"]["name"] == "native-"+arm+"-omega6-trial"
    trial["config"]["run"]["eval_limit"] = 0
    trial["config"]["name"] = "native-"+arm+"-omega6-formal"
    assert trial == meta, "trial environment or code differs from formal"


def archive_boundary(out, resume, old, meta, r, q, initial):
    from native_check import verify
    assert r > 0 and q == 60*r and latest(out/"ckpt") == resume.name
    assert max(int(p.stem.split("-")[-1]) for p in (out/"rounds").glob("round-*.json")) == r
    h = verify(out,r)
    backup = out/"pre-u24"
    backup.mkdir(exist_ok=True)
    target = backup/resume.name
    if not target.exists():
        with resume.open("rb") as fp:
            atomic(target,lambda f: shutil.copyfileobj(fp,f,4<<20))
    assert sha(target) == h
    def write(name,data):
        file = backup/name
        if file.exists():
            assert json.loads(file.read_text()) == data
        else:
            atomic(file,lambda f:f.write(json.dumps(data).encode()))
    write("config.json",old)
    write("boundary.json",dict(round=r,questions=q,sha256=h,adapters=initial,
                              old=digest(old),new=digest(meta),first_new_round=r+1))
    print("INA_O_UPGRADE",r,q,h,flush=True)
