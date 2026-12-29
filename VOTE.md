# Answer-free training on CRUX and Erdős

Use this release only for the answer-free 4B comparison. No runs are scheduled by checkout.
Use a clean export and the F4 native environment. The absolute root is new, persistent and
outside the checkout. Each path has a separate run lock. Never deploy on top of a live job.

- F4 with strict vote. Run `bash launch_vote.sh GPU BENCH ROOT`.
- Fixed training bank with strict vote. Run `bash launch_fixed.sh GPU BENCH ROOT TTRL`.
- Fixed training bank with cluster-frequency reward. Run `bash launch_fixed.sh GPU BENCH ROOT EMPO`.

All use eight draws per training group. 30,000 includes abstentions and unanimous groups.
Only the evaluator has test labels. Fixed training prompts are projected onto ID and question.
F4 uses self-generated questions. CRUX executes no generated training programs to obtain
answers. Erdős checks syntax and connectivity constraints without computing training targets.
All use canonical typed literals or integers, ignore truncated votes and retain the original
denominator. Solver C remains the F4 evaluation target. Use the original held-out U24 scorer.
The protocols adapt ideas from https://arxiv.org/abs/2504.16084 and https://arxiv.org/abs/2504.05812
to training splits. No test-time learning. Neither baseline reproduces all settings from the paper.

Vote needs five identical valid answers. The agreement rate replaces correctness in F4
immediate and delayed terms. Abstentions give zero solver advantage and zero raw quality.
The remaining F4 validity and diversity terms are retained. EMPO uses cluster count divided by
eight and keeps groups with entropy between 0.2 and 1.8 nats and a repeated valid answer.
Malformed responses are separate singletons for entropy and earn zero. These thresholds are
local adaptations. Compare vote acceptance, informative groups, truncation, label concentration
and test accuracy. Do not interpret consensus as accuracy. Report the different training
question sources and solver update counts. An extra fixed-source control is needed for a
causal claim about the reward alone.

Run `PYTHONPATH=. python tests/check_vote.py` to test the label boundary and training plumbing.
Formal GPU startup must check R0, early parameter updates, group coverage, throughput, checkpoint
integrity and zero train/eval preemptions. Preserve all groups. No discarded warmup.

## CRUX TTRL revision for the R39 continuation

The initial 1,248 groups used five-of-eight. After the reviewed no-signal stop,
the sole opt-in continuation uses a unique, repeated modal valid answer. All
singletons, ties and empty votes abstain. A unanimous vote still has no advantage
variance. The old five-vote coverage is logged in parallel on the same draws.
This is a mixed-policy continuation and must be labeled as such in comparisons.
Other methods and Erdős are unchanged. Retain the original checkpoint separately
before resuming because the rolling mirror retains only three versions.

Use the same launch_fixed.sh command with INA_TTRL_CONTINUATION=crux-unique-repeated-v1
on the existing CRUX TTRL directory for every subsequent resume. The code validates
the exact parent metadata, records the transition independently and starts the
new eight-round no-signal counter only once. The total budget stays at 30,000.
