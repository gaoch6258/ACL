"""Validate a prepared Qwen3 node cache and exercise real cross-mount writes without GPUs."""
import json
import os
from pathlib import Path
import sys
import tempfile
from rsi.train.local_ckpt import LocalMirror, latest, sha


def mount(path):
    # OverlayFS can report different device numbers for files and directories on
    # one mount. fdinfo follows the final symlink and identifies its real mount.
    fd=os.open(path,os.O_PATH | os.O_CLOEXEC)
    try:
        fields=Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
        return next(line.split()[1] for line in fields if line.startswith("mnt_id:"))
    finally:
        os.close(fd)


def main(cache, source, scratch):
    import torch, peft, transformers, vllm
    from field_env import ENVS
    cache=cache.resolve()
    assert cache.stat().st_uid==os.getuid() and cache.stat().st_mode & 0o022 == 0
    local=mount(cache)
    mounts={line.split()[0]:line.split(" - ",1)[1].split()[0]
            for line in Path("/proc/self/mountinfo").read_text().splitlines()}
    assert mounts[local] in ("ext4","overlay","xfs","btrfs"),mounts[local]
    print("RSI_MOUNTS",local,mounts[local],mount(scratch),mounts[mount(scratch)])
    assert local!=mount(scratch) and local!=mount(source)
    for module in (torch,peft,transformers,vllm):
        assert mount(Path(module.__file__))==local,module.__file__
        print(module.__name__,module.__version__,module.__file__)
    model=cache/"models/Qwen3-4B-Base"
    expected=["4c807e2503d68ae373d508689d00a41f4b33f33c2536da97ab81a20caddc1241",
              "f4707585548b2fc75a6b1d732e8465c62040a8699903c32850781beeb9b27826",
              "c7b1aa8fb672de2e00423c99876926022e50b18d4f0d140670788510a27f9965"]
    index=model/"model.safetensors.index.json"
    assert sha(index)=="d6c42883a895dfef5b0080ed2116a1bcd764f558406b98923d675978a1abf29c"
    shards=sorted(set(json.loads(index.read_bytes())["weight_map"].values()))
    for name,digest in zip(shards,expected,strict=True):
        assert mount((model/name))==local and sha(model/name)==digest
    for f in model.iterdir():
        if f.is_file():
            assert mount(f)==local
    cfg=transformers.AutoConfig.from_pretrained(model,local_files_only=True)
    tok=transformers.AutoTokenizer.from_pretrained(model,local_files_only=True)
    assert cfg.model_type=="qwen3" and tok.eos_token_id==151643 and tok.chat_template
    for b,cls in ENVS.items():
        env=cls(data_dir=cache/"data" if b=="omega6" else cache/"data"/b)
        for part in getattr(env,"parts",{"one":env}).values():
            for split in part.holdout_splits:
                f=part.data_dir/(split+".jsonl")
                src=source/f.relative_to(cache/"data")
                assert mount(f)==local and sha(f)==sha(src),f
        sizes=[len(env.holdout(split)) for split in env.holdout_splits]
        assert sizes==dict(knights=[500],crux=[800],erdos=[296],omega6=[600,300])[b]
        print(b,sizes)
    with tempfile.TemporaryDirectory(dir=scratch) as out, tempfile.TemporaryDirectory(dir=cache) as tmp:
        m=LocalMirror(out,tmp,2)
        m.save("round-000001.pt",dict(round=1,w=torch.arange(1048576)))
        m.close()
        assert latest(m.remote)==latest(m.local)=="round-000001.pt"
        assert sha(m.remote/latest(m.remote))==sha(m.local/latest(m.local))
        m=LocalMirror(out,Path(tmp)/"new",2)
        assert torch.load(m.resume_path(),weights_only=True)["round"]==1
        m.close()
    marker=cache/".rsi-base-ready"
    marker.write_text("906bfd4b4dc7f14ee4320094d8b41684abff8539\n")
    print("RSI_LOCAL_READY",cache)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("run checks without -O")
    main(*map(Path,sys.argv[1:]))
