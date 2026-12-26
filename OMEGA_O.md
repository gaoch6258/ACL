# OMEGA6 O1–O7

All seven runs start from Base in separate directories. They use the V6 matched revision window with three role-specific rank-16 adapters, 12 source groups and 48 edit groups per round, eight answers per group, 500 rounds, seed 17 and formal greedy evaluation of C alone at zero, each crossing of 1,024 groups and 30k. Native vLLM 0.8.5.post1 with 24 sequences and no prefix cache. Enforce capacity and fail on any preemption. The original effab76 runs skipped the pilot. Switching to the bounded scheduler requires a measured pass for each arm. Use launch_native.sh GPU omega6 ABSOLUTE_ROOT O1 through O7 with the same node cache and NATIVE_ENV as E.

| Arm | Base | Changes to V6 |
|---|---|---|
| O1 | 8B | Reference |
| O2 | 8B | Structural edit |
| O3 | 4B | Structural edit |
| O4 | 4B | Structural edit plus C feedback |
| O5 | 8B | Structural edit plus C feedback |
| O6 | 4B | Structural edit plus B valid-only centering |
| O7 | 4B | Concise C training prompt only |

For structural arms, B's first revision attempt uses the same eight-digit action space for all four rows of each draft column. Both samples use the same constrained vocabulary at rollout and in the loss. The model selects mathematical operations and operands. The compiler checks the transformed exercise and quota. A failed first attempt returns to free JSON and then the usual numerical fallback. Only the treated rows receive A's example and B's experience. Training metrics distinguish actual edit adoption, failed edits and fallback. Linear systems optionally hide a constant behind one or two fresh variables whose triangular definitions preserve the verified solution. The existing structural signature retains the dimensions and the instance signature includes the substitution.

Feedback arms store up to three compact C examples from the last completed round of that family, with hits, length caps and common parsed wrong answers. Both comparison arms see the same lagged summary. No current C answer or held-out example enters a prompt. O6 normalizes only valid B revisions and assigns each retained reject an independent -1. O7 changes only C training, with no evaluation prompt changes. All A credits and the original QA grader are retained.

The 8B runs use activation checkpointing, a training microbatch token budget of 3,072 and vLLM pool fraction 0.50. The group count, updates, decoding limits and eval protocol stay fixed. The 4B settings follow V6. Report a failed guard without reducing evaluation concurrency or changing the model.


## U24 upgrade

Code revision 3be14c3 schedules 12 B and 48 C solver groups through the native V0 engine.
Each admission reserves eight slots and only completed sequences release their slots.
The three C matrices retain the original per-request seeds and return order. GPU batch
composition can affect floating point results and sampled text. Greedy evaluation
continues through the original scheduler. B edits now carry the same ten allowed
token IDs into training for accepted and rejected proposals. Earlier rounds retain
their original training history.

Use a separate trial root with the same node-local Base weights, data and environment.
Run `INA_TRIAL_ONLY=1 bash launch_native.sh GPU omega6 ABSOLUTE_TEST_ROOT ARM`.
The trial evaluates 32 examples per split twice at zero and again after three full
training rounds. It reloads the round-one checkpoint, requires all three roles to
update, and rejects KV preemption. The speed check uses total groups divided by
time in the three rounds, including generation, verification, optimization and
adapter publication. The minimum is 110% of the earlier training throughput
(O4 uses O6 as a proxy). This is an admission check, not a matched speed comparison.

Before signaling a running trainer, validate the exact trial and old manifest,
check ownership and arrange exclusive access. After graceful stop verify that
the latest local and durable checkpoint match the last completed round.
Use `INA_O_TRIAL_DIR=ABSOLUTE_TEST_ROOT/trial bash launch_native.sh GPU omega6 ABSOLUTE_ORIGINAL_ROOT ARM`
with INA_TRIAL_ONLY unset. The migration checks the pinned legacy source manifest
and exact settings, retains a verified copy under formal/pre-u24, restores the
optimizer, adapters, RNG, counters, memory and pending evaluation, and records the
first upgraded round in boundary.json. Verify subsequent progress and preemption
counters before treating the switch as successful.
