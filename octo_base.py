"""OctoThinker Llama base. Use the same completion format for train and evaluation."""

import hashlib, json, sys
from pathlib import Path
from field_base import BaseKnights, BasePolicy
from set_env import create, SIZES

MANIFEST = json.loads(Path(__file__).with_name("octo_model.json").read_text())
MODEL = MANIFEST["repo"].split("/")[-1]


class OctoPolicy(BasePolicy):
    def render(self, prompt):
        return render(self.tokenizer, prompt)


def render(tok, prompt):
    if isinstance(
        prompt, str
    ):  # Preserve the Knights answer prefill, including its stop marker.
        text = prompt
    else:
        assert len(prompt) == 1 and prompt[0]["role"] == "user"
        text = "Question: " + prompt[0]["content"] + "\nAnswer:\n"
    return tok.bos_token + text


def verify(path, weights=True):
    for name, (size, digest) in MANIFEST["files"].items():
        if not weights and name not in (
            "tokenizer.json",
            "tokenizer_config.json",
            "config.json",
            "generation_config.json",
        ):
            continue
        f = path / name
        assert f.stat().st_size == size, name
        h = (
            hashlib.sha256()
            if len(digest) == 64
            else hashlib.sha1(("blob " + str(size) + "\x00").encode())
        )
        with f.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                h.update(chunk)
        assert h.hexdigest() == digest, name
    cfg = json.loads((path / "config.json").read_text())
    assert (cfg["model_type"], cfg["architectures"], cfg["vocab_size"]) == (
        "llama",
        ["LlamaForCausalLM"],
        128256,
    )


def check_inputs(tok, e):
    assert (tok.bos_token_id, tok.eos_token_id, len(tok)) == (128000, 128001, 128256)
    digits = [tok.encode(str(i), add_special_tokens=False) for i in range(10)]
    assert all(len(z) == 1 and tok.decode(z) == str(i) for i, z in enumerate(digits))
    assert len({z[0] for z in digits}) == 10
    report = {}
    for split, count in SIZES[e.name].items():
        queries = e.holdout(split)
        assert len(queries) == count
        h = hashlib.sha256()
        peak = 0
        for t in queries:
            p = render(tok, e.solver_prompt(t))
            ids = tok.encode(p, add_special_tokens=False)
            assert ids[0] == 128000 and ids.count(128000) == 1 and 128001 not in ids
            assert len(ids) + e.solver_max_tokens <= 4096, (
                e.name,
                split,
                t.key,
                len(ids),
            )
            if e.name == "knights":
                import knights_k2
                assert knights_k2.allowed(tok,p) and 3 <= len(knights_k2.roster(p)) <= 7
            h.update(
                json.dumps([t.key, ids, t.gold], separators=(",", ":")).encode() + b"\n"
            )
            peak = max(peak, len(ids))
        report[split] = dict(
            n=count,
            prompt_max=peak,
            answer_budget=e.solver_max_tokens,
            sha256=h.hexdigest(),
        )
    return report


if __name__ == "__main__":
    from transformers import AutoTokenizer

    path = Path(sys.argv[1])
    verify(path, weights="--metadata" not in sys.argv)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    for b in sys.argv[3:]:
        if b.startswith("--"):
            continue
        data = str(Path(sys.argv[2]) / ("data" if b == "omega6" else "data/" + b))
        e = BaseKnights(data_dir=data) if b == "knights" else create(b, data)
        print("OCTO_INPUTS", b, check_inputs(tok, e))
