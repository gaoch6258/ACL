"""CPU checks for Direct sampler recovery and batched gradient operations."""
import json
import tempfile
from pathlib import Path
import torch
from rsi.core.comm import Solo
from rsi.policy.learner import Learner
from rsi.train.continuity import legacy_calls


def streams():
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        (out / 'rounds').mkdir()
        q = 0
        for step, n in enumerate([0, 1, 4, 3], 1):
            q += n
            rec = dict(round=step, questions=q, unique=n, solver_samples=8*n,
                       timing=[{}, {}], trees=[{}]*4)
            (out / 'rounds' / f'round-{step:06}.json').write_text(json.dumps(rec))
        splits = ['test_in', 'test_out']
        lines = [dict(round=r, questions=v, split=s) for r, v in [(0, 0), (3, 5)]
                 for s in [*splits, 'family_test_in']]
        (out / 'evals.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in lines))
        assert legacy_calls(out, 4, 8, 2, splits, 5) == [11, 10]
        with (out / 'evals.jsonl').open('a') as f:
            f.write(json.dumps(lines[0])+'\n')
        try:
            legacy_calls(out, 4, 8, 2, splits, 5)
        except ValueError:
            pass
        else:
            raise AssertionError('duplicate evaluation not detected')


def gradients(device='cpu'):
    torch.manual_seed(17)
    params = {i: torch.nn.Parameter(torch.randn(16, 128 + i, device=device)) for i in range(12)}
    buf = {r: {k: torch.randn_like(v) for k, v in params.items()} for r in ['answer', 'problem']}
    def run(fast):
        learner = object.__new__(Learner)
        learner.fast, learner.params = fast, params
        learner._role_grads = buf.copy()
        learner._role_weight = dict(answer=0.625, problem=1.)
        learner._balance(Solo())
        return [v.grad.clone() for v in params.values()]
    old, new = run(False), run(True)
    assert all(torch.equal(a, b) for a, b in zip(old, new, strict=True))
    packed = torch.cat([t.flatten() for t in old])
    new = [torch.empty_like(t) for t in old]
    torch._foreach_copy_(new, [p.view_as(t) for p, t in
        zip(packed.split([t.numel() for t in new]), new, strict=True)])
    assert all(torch.equal(a, b) for a, b in zip(old, new, strict=True))


if __name__ == '__main__':
    streams()
    gradients()
    if torch.cuda.is_available():
        gradients('cuda')
    print('DIRECT_FAST_CHECK_OK')
