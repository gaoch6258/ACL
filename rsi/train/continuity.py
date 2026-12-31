"""Recover the per-rank vLLM call index for a clean, single-launch Direct run."""
import json
from pathlib import Path


def legacy_calls(out, end, questions, world, splits, every):
    """Only for an uninterrupted G8 run with separate probe RNG and full holdouts."""
    out = Path(out)
    if not every or not splits:
        raise ValueError("Expected periodic evaluation with explicit splits")
    calls = [0] * world
    expected = [(0, 0)]
    q = 0
    for i in range(1, end + 1):
        rec = json.loads((out / 'rounds' / f'round-{i:06}.json').read_text())
        n = rec['unique']
        roots = len(rec['trees'])
        if (rec['round'] != i or rec['questions'] != q + n or roots != 4
                or len(rec['timing']) != world or rec['solver_samples'] != n * 8):
            raise ValueError(f'Inconsistent Direct history at round {i}')
        for rank in range(world):
            calls[rank] += int(roots > rank) + int(n > rank)
        if (q + n) // every > q // every:
            expected.append((i, q + n))
        q += n
    if q != questions:
        raise ValueError('Round history disagrees with LATEST')
    records = [json.loads(line) for line in (out / 'evals.jsonl').read_text().splitlines()]
    for split in splits:
        actual = [(r['round'], r['questions']) for r in records if r['split'] == split]
        if actual != expected:
            raise ValueError(f'Incomplete or duplicate evaluations for {split}')
    return [c + len(expected) * len(splits) for c in calls]
