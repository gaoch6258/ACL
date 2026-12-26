# Independent INA, H0–H5

The original warm-start protocol used the pinned source tree at 51ee860. See below for the separate Erdős protocol. A proposes inspirations, B attempts them and revises drafts, C solves the resulting tasks. Only C is evaluated on benchmark test sets. Each arm includes the same first 6,000 groups per task. Warmup belongs to H0. A receives copy and rejection penalties with the usual KL term. Its delayed quality difference is measured but omitted from optimization. Rounds 101–500 add 24,000 groups to each arm.

| Arm | Intervention after the fork |
| --- | --- |
| H0 | Continue warmup objectives |
| H1 | Enable A's delayed reward |
| H2 | H1 with B parameters and optimizer frozen |
| H3 | Alternate 20 rounds updating AC with 20 updating BC |
| H4 | H1 with B anchored every 20 rounds, sampled-token KL coefficient 0.02 |
| H5 | H1 with B informed of the previous same-family C outcomes |

H0 must have an independent, validated three-round trial before warmup. The trial checks a 32-item zero evaluation, cross-process resume after 60 groups, 180-group evaluation, KV capacity, preemption counters, role updates, proposal validity, the local and durable checkpoint digests and throughput. Use the supervisor for the full zero evaluation and shared-fork gates. Keep one serving and evaluation configuration per comparison. Do not pool trials and formal results. Archive R100 for H0, R300 and R500 for every arm.

## Measuring A independently

Run the separate diagnostic in a clean checkout with the same training source hashes. Set NATIVE_ENV and RSI_NODE_CACHE to verified node caches. Use absolute paths to the trusted pin directories and a *new* local output directory for each candidate. Only use idle, assigned devices. No diagnostic output is consumed by training.

```sh
bash diagnostics/run.sh "$GPU" "$H0/formal/pins/r100" "$H0/formal/pins/r300" "$REPORT/control300"
bash diagnostics/run.sh "$GPU" "$H0/formal/pins/r100" "$H1/formal/pins/r300" "$REPORT/H1-300"
python diagnostics/compare.py "$REPORT/control300" "$REPORT/H1-300"
```

Repeat for other arms and R500. For a preliminary smoke check, use the R100 pin for both inputs. These scripts only read training snapshots. Keep outputs, including task content, on cluster storage.

Use the same R100 memory, fixed B and C, disjoint evaluation request seeds, drafts and masks. Each A independently proposes four questions. Select two from each without looking at scores and randomly interleave them in a 4×4 matrix. Every column contains a self-revision and three inspired revisions. Score each origin within each column first, then average over columns. The self-revision input and decoded answer hashes must match across compared runs. The first three matrices repeat as a reproducibility check. Each candidate costs 48 matrices plus three replay matrices, hence 8,160 solver responses, plus proposals. Report this cost separately.

T measures the candidate-inspired quality, S the self-revision quality, I their difference. Delta compares the candidate with early A in the same matrix. The primary development comparison subtracts H0's delta at the same stage. The 16 batches of three matrices are resampled within difficulty strata, with equal weight per stratum. Knights has five strata so one receives four batches and the others three. Intervals describe panel variability at a single training seed. Exploratory comparisons involving a changed B schedule also include that intervention. Only H1 vs H0 isolates the addition of the delayed reward under joint training. Independent confirmation requires new drafts and a matched no-reward control for the selected schedule.

## Erdős factorial experiment

Use revision 6f068d8 of the training code. All four arms start at zero with the same E3 sampler and independent 4B Base LoRA adapters for A, B and C. Each run covers 500 rounds of 60 groups. H0 and H1 have no student feedback. H0F and H5 expose the previous same-band aggregate to B starting in round 10. H1 and H5 apply the delayed difference to A. H0 and H0F still log it. Hold constant all other penalties and the KL term.

Use numeric GPU ordinals with native V0 and verify the physical UUID. New Erdős H launches start directly in formal mode, evaluate 296 items at zero, verify the first checkpoint and check the first 3 and 10 rounds in place. The first 600 groups count toward 30k. Save evidence in formal/acceptance. Keep failure records and resolve the cause before resuming. Compare the full zero signatures across arms.

The four live jobs launched at 6f068d8 have a separate directory for the first ten rounds. The controller uses diagnostics/keep_prefix.py at 7aaacda after the original launcher has saved the full R0 evaluation. Retain the initial model pin, the R10 train state, and the first ten round logs. Exclude all 32-item probes. Require identical full zero signatures before advancing to R11. Keep the original checkout for these jobs and their diagnostics. Record C accuracy when crossing each 1,024-group interval and at 30,000. Compare H1 minus H0 and H5 minus H0F over the last five common formal evaluation points. Report both differences, their interaction and each final accuracy. Do not use the trials for model selection.

For offline analysis retain the H0 R0 directory and the sibling formal/zero.json files. Keep both partners and the starting memory fixed. Replay the same nine graph conditions four times each, drawing 108 matrices and repeating three for a consistency check. The H1 diagnostic prompt with no feedback is shared across arms to test transfer. Each candidate costs 17,760 solver responses plus proposals. At each of R100, R200, R300, R400 and R500 use the same H0 R0 anchor for all four candidates. Use only a separately allocated idle GPU. Example for R100

```sh
for arm in H0 H1 H0F H5; do
  bash diagnostics/run.sh "$GPU" "$PINS/H0/formal/pins/r0" "$PINS/$arm/formal/pins/r100" "$REPORT/$arm-100"
done
python diagnostics/compare.py "$REPORT/H0-100" "$REPORT/H1-100"
python diagnostics/compare.py "$REPORT/H0F-100" "$REPORT/H5-100"
```

Keep checkpoints and outputs on authorized cluster storage. The two feedback levels are assigned to different hosts. A second seed with reversed placement is needed to separate the host effect from feedback.

When every formal run has finished, use the command below inside authorized storage. It checks the 296 ordered (ID, correct, truncated) triples at zero, requires a full evaluation schedule with no recorded preemptions, and compares the final five common points including 30k. It does not require or compare generated response strings.

```sh
python diagnostics/erdos_results.py "$PINS/H0" "$PINS/H1" "$PINS/H0F" "$PINS/H5"
```
