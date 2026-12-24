"""Preflight and checkpoint checks for the isolated 8B SoC CRUX run."""
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

NAME = "q23-8b-gate2-crux-ppo"
REVISION = "soc-exec-hard-v2-ppo"


def read(path):
    return json.loads(path.read_bytes())


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def check_handoff(row, commit, mode):
    require(
        row.get("host") == 62910580 and row.get("gpu") == 5 and row.get("id") == NAME
        and row.get("commit") == commit and row.get("stage") == mode
        and row.get("predecessor") == "q23-8b-vd2-crux",
        "handoff does not authorize this stage, commit and card",
    )


def check_4b(row):
    require(
        row.get("base") == "Qwen3-4B-Base" and row.get("bench") == "crux"
        and row.get("revision") == REVISION and row.get("seed") == 17
        and type(row.get("validated_questions")) is int and 2000 <= row["validated_questions"] <= 30000
        and row.get("stable") is True,
        "4B CRUX has no accepted evidence of stability through at least 2000 groups",
    )


def digest(path):
    with path.open("rb") as handle:
        value = hashlib.sha256()
        for block in iter(lambda: handle.read(4 << 20), b""):
            value.update(block)
    return value.hexdigest()


def checkpoint(root):
    latest = read(root / "ckpt/latest.json")
    require(re.fullmatch(r"round-\d{6}", latest), "invalid checkpoint name")
    directory = root / "ckpt" / latest
    meta = read(directory / "meta.json")
    match = int(latest.split("-")[-1])
    config = meta["config"]
    require(
        config["step"] == match and 0 < config["q"] <= 30000
        and meta["options"].get("base") == "Qwen3-8B-Base"
        and meta["options"].get("revision") == REVISION
        and set(meta["sizes"]) == {"solver.pt"},
        "unsupported checkpoint identity",
    )
    hashes = dict(line.split()[::-1] for line in (directory / "SHA256SUMS").read_text().splitlines())
    require(set(hashes) == {"meta.json", "solver.pt"}, "invalid checkpoint manifest")
    for name, expected in hashes.items():
        require(digest(directory / name) == expected, "persistent checkpoint checksum mismatch")
    require((directory / "solver.pt").stat().st_size == meta["sizes"]["solver.pt"], "size mismatch")
    row = read(root / "rounds" / (latest + ".json"))
    require(
        (row["round"], row["questions"], row["updates"]) == (match, config["q"], meta["steps"]),
        "checkpoint does not match persistent round",
    )
    return directory, row, hashes


def restore(durable, local):
    source, row, hashes = checkpoint(durable)
    latest = local / "ckpt/latest.json"
    dst = latest.parent / source.name
    if latest.is_file():
        require(read(latest) == source.name, "local and durable latest differ")
        for name, value in hashes.items():
            require(digest(dst / name) == value, "local and durable checkpoint differ")
        return
    require(not dst.exists(), "orphan local checkpoint needs inspection")
    latest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=latest.parent) as temp:
        staged = Path(temp) / source.name
        shutil.copytree(source, staged)
        for name, value in hashes.items():
            require(digest(staged / name) == value, "restore copy checksum mismatch")
        staged.rename(dst)
    for name in ("config.json", "evals.jsonl"):
        if (durable / name).is_file():
            shutil.copy2(durable / name, local / name)
    pending=durable / "online24-pending.json"
    if pending.is_file() and read(pending)==dict(round=row["round"],questions=row["questions"]):
        shutil.copy2(pending,local / pending.name)
    for directory in ("rounds", "eval"):
        if (durable / directory).is_dir():
            shutil.copytree(durable / directory, local / directory, dirs_exist_ok=True)
    temp = latest.with_suffix(".tmp")
    temp.write_text(json.dumps(source.name))
    temp.replace(latest)


def evaluation(root, row):
    r, q = row["round"], row["questions"]
    proof = read(root / "eval" / f"{r:06d}-test.online24.json")
    require(
        proof == dict(round=r, questions=q, split="test", requests=800, max_seqs=24,
                      preemptions=0, train_max_seqs=24, restored=24),
        "missing 800-item eval24 scheduling proof",
    )
    scores = (root / "evals.jsonl").read_text().splitlines()
    require(
        any(z["round"] == r and z["questions"] == q and z["total"] == 800
            and z["split"] == "test" and 0 <= z["correct"] <= 800 for z in map(json.loads, scores)),
        "missing complete evaluation",
    )


def trial_result(root):
    _, row, _ = checkpoint(root)
    proof = read(root / "PASS")
    config = read(root / "config.json")
    require(
        config.get("smoke") is True and config.get("bench") == "crux" and config.get("seed") == 17
        and (proof["round"], proof["questions"]) == (row["round"], row["questions"])
        and proof["round"] >= 3 and proof["mixed"] >= 2 and proof["valid"] > 0
        and proof["qph"] >= 120 and proof["peak"] < 72
        and all(proof["signal"].get(k, 0) > 0 for k in ("solver", "proposer")),
        "8B restart trial has no qualifying evidence",
    )
    evaluation(root, row)


def self_check():
    approval = dict(host=62910580, gpu=5, id=NAME, commit="commit", stage="trial",
                    predecessor="q23-8b-vd2-crux")
    check_handoff(approval, "commit", "trial")
    proof = dict(base="Qwen3-4B-Base", bench="crux", revision=REVISION, seed=17,
                 validated_questions=2450, stable=True)
    check_4b(proof)
    for action in (
        lambda: check_handoff(approval, "commit", "formal"),
        lambda: check_4b(dict(proof, validated_questions=1999)),
        lambda: check_4b(dict(proof, stable=False)),
    ):
        try:
            action()
        except RuntimeError:
            continue
        raise AssertionError("invalid evidence admitted")
    print("SOC8_ADMISSION_OK")


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    if mode == "--self-check":
        self_check()
    elif mode in ("trial", "formal"):
        approval, evidence, commit, trial = args
        check_handoff(read(Path(approval)), commit, mode)
        if mode == "formal":
            check_4b(read(Path(evidence)))
            require(read(Path(trial).parent / "trial-commit.json") == commit, "trial belongs to a different commit")
            trial_result(Path(trial))
    elif mode == "restore":
        restore(*map(Path, args))
    elif mode == "trial-result":
        trial_result(Path(args[0]))
    elif mode == "finish":
        destination, source = map(Path, args)
        directory, row, _ = checkpoint(destination)
        final = dict(questions=30000, round=row["round"], latest=directory.name)
        require(read(source / "DONE") == final, "missing matching terminal checkpoint")
        evaluation(destination, row)
        temp = destination / ".DONE.tmp"
        temp.write_text(json.dumps(final))
        temp.replace(destination / "DONE")
    else:
        raise SystemExit("unsupported admission action")
