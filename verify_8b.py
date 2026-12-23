"""Confirm the two complete Qwen3-8B-Base copies before enabling the launcher."""
import json
import sys
from pathlib import Path
from verify_node import sha, mount

REV = "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"
SHARDS = [
    "9983f1b9ef2f60e7c3730d9bc11ada914e6ec630639b5b020a89bd158cd0446b",
    "9aa12339835bf7a093d3d0b0a0d2d77f8538301cfc7f8e7ec7a585858ebf7a1f",
    "c7dd5a191c8da555def0714550375b3c0117751add408fcdda0c2a79ac0186bc",
    "ad8b708792105133e03fe19e2d56c89c709f677f01285f8b3ede8947d59fd9fe",
    "fbf24915d47ea030bb68ab0b9488f4515a907185baa6dc26837c9c3f2326a550",
]


def check(cache, archive):
    from transformers import AutoConfig, AutoTokenizer
    assert (cache / ".rsi-base-ready").exists()
    local = cache / "models/Qwen3-8B-Base"
    assert archive.name == local.name and mount(archive) != mount(cache)
    index = "model.safetensors.index.json"
    expected = [f"model-{i:05d}-of-00005.safetensors" for i in range(1, 6)]
    for name in [index, "config.json", "tokenizer.json", "tokenizer_config.json", *expected]:
        src, dest = archive/name, local/name
        assert mount(src) == mount(archive) and mount(dest) == mount(cache)
        digest = sha(dest)
        assert digest == sha(src), name
        if name in expected:
            assert digest == SHARDS[expected.index(name)], name
        print(name, digest, flush=True)
    assert sorted(set(json.loads((local/index).read_bytes())["weight_map"].values())) == expected
    cfg = AutoConfig.from_pretrained(local, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(local, local_files_only=True)
    assert (cfg.model_type, cfg.hidden_size, cfg.num_hidden_layers) == ("qwen3",4096,36)
    assert tok.eos_token_id == 151643 and tok.chat_template
    (cache / ".rsi-8b-ready").write_text(REV+"\n")
    print("READY_8B", REV)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    check(*(Path(x).resolve() for x in sys.argv[1:]))
