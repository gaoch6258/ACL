# OMEGA6 O1–O7

All seven runs start from Base in separate directories. They use the V6 matched revision window with three role-specific rank-16 adapters, 12 source groups and 48 edit groups per round, eight answers per group, 500 rounds, seed 17 and formal greedy evaluation of C alone at zero, each crossing of 1,024 groups and 30k. Native vLLM 0.8.5.post1 with 24 sequences and no prefix cache. Enforce capacity and fail on any preemption. Only these O arms bypass the pilot by request. Never synthesize a trial pass. Use launch_native.sh GPU omega6 ABSOLUTE_ROOT O1 through O7 with the same node cache and NATIVE_ENV as E.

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

The 8B runs use activation checkpointing, a training microbatch token budget of 3,072 and vLLM pool fraction 0.50. The group count, updates, decoding limits and eval protocol stay fixed. The 4B settings follow V6. First formal launch is the first hardware execution. Report a failed guard without reducing evaluation concurrency or changing the model.
