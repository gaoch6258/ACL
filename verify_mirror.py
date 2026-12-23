"""Offline async I/O checks. All state is temporary."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import torch
from rsi.train.local_ckpt import LocalMirror,latest,sha


def verify():
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        out=root/"durable"
        m=LocalMirror(out,root/"node",2)
        def save(i):
            m.save(f"round-{i:06d}.pt",dict(round=i,x=torch.arange(i)))
        started,go=Event(),Event()
        publish=m.publish
        def delay(n):
            started.set()
            assert go.wait(10)
            publish(n)
        m.publish=delay
        save(1)
        assert started.wait(4) and latest(m.local) and not latest(m.remote)
        go.set()
        m.flush()
        m.publish=publish
        for i in range(2,5):
            save(i)
        m.flush()
        for d in (m.remote,m.local):
            assert len(list(d.glob("*.pt")))==2
            f=d/latest(d)
            assert sha(f)==Path(str(f)+".sha256").read_text()
        assert m.resume_path().parent==m.local
        def fail(n):
            raise IOError("simulated outage")
        m.publish=fail
        save(5)
        try:m.close()
        except IOError:pass
        else:raise AssertionError()
        assert latest(m.remote)=="round-000004.pt"
        m=LocalMirror(out,root/"node",2)
        assert latest(m.remote)=="round-000005.pt"
        m.close()
        m=LocalMirror(out,root/"other-node",2)
        assert torch.load(m.resume_path(),weights_only=True)["round"]==5
        m.close()
        assert not list(root.rglob("*.tmp"))
    print("Verified overlap, integrity, retention, copy failure, restart and node replacement")


if __name__=="__main__":
    verify()
