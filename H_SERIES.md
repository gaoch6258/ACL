# Independent INA, H0–H5

Training uses the pinned source tree at 51ee860. A proposes inspirations, B attempts them and revises drafts, C solves the resulting tasks. Only C is evaluated on benchmark test sets. Each arm includes the same first 6,000 groups per task. Warmup belongs to H0. A receives copy and rejection penalties with the usual KL term. Its delayed quality difference is measured but omitted from optimization. Rounds 101–500 add 24,000 groups to each arm.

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
