"""Synthetic sampler, real environments and matrix construction, incl. resume."""

import pickle, json, random
from types import SimpleNamespace as NS
from unittest.mock import patch
from verify_native import Stream, create, BaseKnights, Memory, cycle
from field_budget import BANDS
import final_two, explore, final_four as f4, higher


def run(bench, arm):
    p = Stream()
    p.backend = NS(omega_stream=True, calls=0)
    env = BaseKnights(None) if bench == "knights" else create(bench, None)
    rng = random.Random(23)
    env.grade = lambda task, text: NS(correct=rng.randrange(2), answer_key=0)
    mem = Memory()

    def generate(policy, gens, mode, seed, numeric, c):
        if mode == "E3" and not numeric:
            c["vd_samples"] += 1
            c["vd_calls"] += 1
        return policy.generate(gens)

    rows = []
    with patch.object(explore, "draws", generate):
        for r in range(1, 7):
            if r == 5:
                mem = pickle.loads(pickle.dumps(mem))
            if arm == 0:
                samples, z = cycle(
                    p, env, NS(world=1), r, lambda _: None, 30000, mem, "F4"
                )
            else:
                from depth_cycle import cycle as serial, steps

                samples, z = serial(p, env, r, lambda _: None, mem, arm)
                assert z["solver_samples"] == 8 * (12 * arm + 24)
                assert (
                    len(samples) == arm
                    and len(samples[2]) == 384
                    and len(z["transfer"]) == 36
                )
                for i in steps(arm):
                    ts = [t for b in z["sets"] if b["author"] == i for t in b["items"]]
                    assert sum(t["self_edit"] for t in ts) == 12
                    assert sum("hits" in t for t in ts) == (
                        48 if i == steps(arm)[-1] else 12
                    )
                    if i == 1:
                        ref = [t["terminal_q"] for t in ts]
                    assert ref == [t["terminal_q"] for t in ts]
                json.dumps(z, allow_nan=False)
            rows.append((z["future"], z["draft_only"], [len(x) for x in samples]))
    print(arm, "ok", flush=True)
    return rows


assert run("crux", 0) == run("crux", 3)
for n in (4, 5, 6):
    run("crux", n)
