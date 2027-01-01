"""Build q23 evaluation files from local RSI holdouts. Refuse any drift."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rsi.envs import make_env

DIGEST = {
    "crux": "0d99c0663664b076d4099c30ef9f5481448854493a455691cbf1dac07ddbd942",
    "erdos": "d030a38b3ba870c8c61a8c959f570f648db12b11650e639df94599d8fe4e82be",
    "knights": "3cb5c8541253b8a03ee04f95bae96f49c04298ac5c18b3527bb9ba48829c0fb6",
    "omega6": "f435eea8b5d248d851a3015a41d3e3279bcf42c13c5f372240890cb35bd20b7a",
}


def panels(data):
    for name, expected in DIGEST.items():
        env = make_env(name, data_dir=data if name == "omega6" else data / name)
        splits = ("test_in", "test_out") if name == "omega6" else ("test",)
        sets = {s: [dict(key=t.key, gold=t.gold, prompt=env.solver_prompt(t))
                    for t in env.holdout(s)] for s in splits}
        blob = json.dumps(dict(families=list(getattr(env, 'families', [])), sets=sets)).encode()
        digest = hashlib.sha256(blob).hexdigest()
        print(name, [len(x) for x in sets.values()], digest)
        if digest != expected:
            raise ValueError("q23 holdout mismatch for " + name)
        yield name, blob


if __name__ == "__main__":
    result = dict(panels(Path(sys.argv[1]).resolve()))
    for bench, raw in result.items():
        dest = HERE / (bench + ".json")
        if dest.exists() and dest.read_bytes() != raw:
            raise FileExistsError(dest)
        if not dest.exists():
            dest.write_bytes(raw)
