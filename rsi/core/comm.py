"""Cross-process communication that does not touch torch's default process group.

vLLM initialises its own single-process group in every worker, so the trainer keeps
its own: a TCPStore for small Python objects and an explicit NCCL group for gradients.
"""
from __future__ import annotations

import os
import pickle
from datetime import timedelta


class Comm:
    def __init__(self):
        self.rank = int(os.environ.get('RANK', 0))
        self.world = int(os.environ.get('WORLD_SIZE', 1))
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        self._step = 0
        self._store = None
        self._nccl = None
        if self.world > 1:
            import torch.distributed as dist
            host = os.environ['MASTER_ADDR']
            port = int(os.environ['MASTER_PORT']) + 17
            self._store = dist.TCPStore(host, port, self.world, self.rank == 0, timedelta(hours=2))
        # torchrun sets this so init_process_group joins the elastic agent's store as a client.
        # vLLM's private single-rank group would then wait forever on its own random port.
        os.environ.pop('TORCHELASTIC_USE_AGENT_STORE', None)

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def all_gather(self, obj):
        """Every rank receives the list of all ranks' objects, in rank order."""
        if self.world == 1:
            return [obj]
        self._step += 1
        key = f'ag/{self._step}'
        self._store.set(f'{key}/{self.rank}', pickle.dumps(obj))
        out = [pickle.loads(self._store.get(f'{key}/{r}')) for r in range(self.world)]
        # Count readers so the last one frees the payloads.
        if self._store.add(f'{key}/done', 1) == self.world:
            for r in range(self.world):
                self._store.delete_key(f'{key}/{r}')
        return out

    def broadcast(self, obj, src: int = 0):
        return self.all_gather(obj if self.rank == src else None)[src]

    def barrier(self):
        self.all_gather(None)

    def all_reduce_(self, tensors):
        """Sum tensors in place across ranks (used for LoRA gradients)."""
        if self.world == 1 or not tensors:
            return
        import torch
        import torch.distributed as dist
        if self._nccl is None:
            prefix = dist.PrefixStore('nccl', self._store)
            self._nccl = dist.ProcessGroupNCCL(prefix, self.rank, self.world)
        flat = torch.cat([t.reshape(-1) for t in tensors])
        self._nccl.allreduce([flat]).wait()
        if os.getenv('RSI_REUSE_BATCH') == '1':
            pieces = flat.split([t.numel() for t in tensors])
            torch._foreach_copy_(tensors, [p.view_as(t) for t, p in zip(tensors, pieces)])
            return
        offset = 0
        for t in tensors:
            n = t.numel()
            t.copy_(flat[offset:offset + n].view_as(t))
            offset += n


class Solo:
    """A one-rank view for work a rank does on its own (two-student mode: each student trains alone)."""
    rank, world, is_main = 0, 1, True

    def all_gather(self, obj):
        return [obj]

    def broadcast(self, obj, src: int = 0):
        return obj

    def barrier(self):
        pass

    def all_reduce_(self, tensors):
        pass
