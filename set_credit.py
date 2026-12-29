"""Per-line credit for four-question completions. No evaluation data used."""

import math


def quality(hits):
    from paper29 import G
    assert 0<=hits<=G
    return 4*hits*(G-hits)/(G*G)


def credit(variant, rows):
    """One prompt, two completions. Sibling similarity maps are within a completion."""
    assert variant in ("A1", "A2", "A3")
    assert 1 <= len(rows) <= 8
    for i, r in enumerate(rows):
        r["q"] = r.get("utility", quality(r["hits"])) if r["valid"] else 0.0
        r["copy_penalty"] = max(0.0, (r["reference_similarity"] - 0.8) * 5.0)
    for i, r in enumerate(rows):
        m = max(
            (
                s * max(0., rows[j]["q"])
                for j, s in r["neighbors"]
                if j != i and i // 4 == j // 4
            ),
            default=0.0,
        )
        r["overlap"] = m
        if not r["valid"]:
            reward = -1.0
        elif variant != "A1" and r["copy"]:
            reward = -0.5
        else:
            reward = 0.1 + r["q"] - max(0., r["q"]) * (0.5 * m if variant == "A3" else 0.0)
            if variant != "A1":
                reward -= 0.3 * r["copy_penalty"]
        r["reward"] = reward
    mu = sum(x["reward"] for x in rows) / len(rows)
    sd = math.sqrt(sum((x["reward"] - mu) ** 2 for x in rows) / max(1, len(rows) - 1))
    for x in rows:
        x["adv"] = (x["reward"] - mu) / (sd + 1e-4) if sd > 1e-9 else 0.0
