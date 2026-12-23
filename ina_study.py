"""Paired interventions on the original 4B macro-INA protocol."""
import math
import os
from statistics import fmean
from set_credit import quality


def selected(bench, scheme):
    name = os.environ["INA_STUDY"]
    valid = {("knights", "independent", "edit"), ("knights", "window", "edit"),
             ("crux", "window", "nofuture"), ("crux", "window", "peritem")}
    if (bench, scheme, name) not in valid:
        raise ValueError("unknown study or incompatible bench/scheme")
    return name


def guidance(band, evidence, history, numeric):
    """Provide actions, not a difficulty selector or a new reward."""
    source = evidence or history
    if not source:
        return ("Create a seed with a unique solution and a reasoning chain across speakers. "
                "Leave room to extend or simplify its logic later. ")
    scores = [x["correct_out_of_8"] for x in source]
    text = ("Act as a puzzle editor. Choose a reasoning dependency to keep and decide how to edit "
            f"its difficulty for exactly {band} speakers. Use the feedback on the source puzzles. ")
    if max(scores) >= 7:
        text += ("For 7-8 successes, increase reasoning depth by coupling claims across speakers, "
                 "using negation or linking implications. ")
    if min(scores) <= 1:
        text += ("For 0-1 successes, keep a core relation but simplify a dependency or remove a "
                 "distracting negation so the student can make progress. ")
    if any(1 < s < 7 for s in scores):
        text += ("For partial success, preserve the challenging inference, revise another link "
                 "and target the observed mistakes. ")
    if not numeric:
        text += "You may nest operators up to three deep. "
    return text + ("Adapt references to the current speaker count, keep a unique solution. "
                   "Change the logical dependencies, not just the names. Output only the edited puzzle.\n")


def trace_edit(items, prior):
    # Shared-context windows have four potential parents. Do not infer a pairing.
    if not prior:
        return None
    q = [quality(t["hits"]) for t in prior]
    return dict(parent_hits=[t["hits"] for t in prior],
                source="single" if len(prior)==1 else "group",
                delta=[x["q"] - fmean(q) for x in items],
                by_parent=[[x["q"] - v for v in q] for x in items])


def verify_round(z, name):
    """Recompute paired credit, its actual contribution and budget from raw trial records."""
    assert z["study"] == name
    groups = {(a["author"],a["depth"],a["slot"]):a for a in z["sets"]}
    assert len(groups)==len(z["sets"]) and len(groups)*4+sum(map(len,z["roots"]))==z["unique"]
    actual=[]
    for (i,depth,j),g in groups.items():
        xs = g["items"]
        assert len(xs)==4
        for t in xs:
            assert math.isclose(t["adv"],t["immediate_adv"]+t["applied_future"],abs_tol=1e-9)
        if depth==2:
            assert all(t["applied_future"]==0 for t in xs)
            if name=="edit":
                assert g["edit"] is not None
                ref=groups[((i-1)%3,1,j if z["roots"][0] else 0)]["items"]
                src=ref if z["roots"][0] else [ref[j]]
                assert g["edit"]==trace_edit(xs,src)
            continue
        nxt=(i+1)%3
        ctl=groups[nxt,1,j]["items"]
        ref=fmean(x["reward"] for x in ctl)
        for k,t in enumerate(xs):
            child=groups[nxt,2,j if z["roots"][0] else k]["items"]
            if name=="peritem":
                assert child[k]["parent_index"]==k and child[k]["parent_key"]==t["key"]
                treatment=child[k]["reward"]
            else:
                treatment=fmean(x["reward"] for x in child)
            expected=treatment-ref
            assert math.isclose(g["future"][k],expected,abs_tol=1e-9)
            assert math.isclose(t["applied_future"],0. if name=="nofuture" else expected,abs_tol=1e-9)
            actual.append(g["future"][k])
        if name=="peritem":
            assert math.isclose(fmean(g["future"]),fmean(x["reward"] for x in child)-ref,abs_tol=1e-9)
    assert actual==z["future"]
