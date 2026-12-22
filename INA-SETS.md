# History-conditioned problem sets for Inspire the Next Agent

This run uses one GPU per experiment and three rank-16 LoRA adapters on a frozen Qwen2.5-3B-Instruct. Each adapter both proposes and solves. All six benchmarks run both protocols with the full historical prompt, copy penalty, within-set diversity term and delayed credit. No historical weights are imported.

Training revision 1bbeae1 retries incomplete sets as JSON lines. Revision 0eb0fea keeps both initial attempts and switches any remaining slots to one problem per completion. The assistant prefix supplies the opening JSON syntax and, for OMEGA6, the current family. The model supplies the content. The prefix is excluded from the loss. Rejected proposals still count toward proposer training. These versions share the same grader, reward, group accounting and held-out tests. The source hashes in each run's config identify the retry protocol. Record the protocol when comparing runs, because retries can change the sampled curriculum. Use matching revisions for controlled comparisons.

## Branches and accounting

The unit of generation is one autoregressive set of four JSON lines per source context, with token credit assigned by line. This adapts the preliminary two-completion single-teacher design to a three-agent experiment. Splitting the tokens after generation preserves the preceding lines in the context of later lines. Invalid drafts receive a negative reward and missing slots are retried. If retries are necessary, a completed set can contain lines from several drafts. The retry count and rejected attempts are separate from the solver budget. A proposal exhaustion or eight consecutive no-signal rounds stops the run for review.

* Independent. Each teacher creates four parents. The next student solves each parent eight times, then creates four descendants per parent. The third student solves them. For each parent, the mean utility of its four descendants minus the utility of the middle student's independent set is added to its proposer advantage. This uses 3 × (4 + 16) = 60 solver groups per round. The total is 500 rounds or 30,000 groups.
* Common ancestor A. All three students independently attempt the same ancestor. Each proposes a set of four. The next student solves the four and designs a new set using those experiences. The last student solves the new set. The paired difference uses the same ancestor, same historical references, same middle teacher and same evaluating adapter. The four initiating lines share that set-level delayed difference. This costs 3 + 12 + 12 = 27 groups per ancestor. The first round has one ancestor and subsequent rounds have two sampled from the final offspring of the previous window. This keeps the steady round close to the independent protocol's 60 groups. 556 rounds give 29,997 groups.

All three adapter versions stay fixed during collection. Updates happen once per adapter per completed round. Each solve uses G=8. A correct count h yields quality h(8−h)/16. The full local reward is 0.1 + Q(1−0.5M) − 0.3P. M is the largest other quality times structural similarity among the other three questions. P is max(0,5(s−0.8)) with s the highest instance similarity to a visible reference, source or syntax exemplar. A literal or canonical copy, including a later exact duplicate in the same set, receives −0.5. A rejected attempt receives −1. Recent rewards are centered and scaled inside each four-slot generation group including its rejected attempts. The delayed difference is added after this step. Set utility is the mean local reward of the four accepted items. No gradient flows through the scorer or another adapter.

## Memory and tasks

The memory is shared by the three agents within a run. Entries contain the problem, latest hit count and round. At most four references are sampled per context from completed rounds, sampling structure buckets first. Each task direction or mathematics family has its own pool. Cold starts use syntax examples. Solver prompts contain the task alone. Structural similarity is a heuristic. It uses typed operation sequences for CRUX, labeled graph neighborhoods and explicit isomorphism checks for Knights, Erdős and Trip, family-specific features for OMEGA6, and expression names with eight independent behavior probes for RobustFill. The memory uses a compact structural key for graphs, so highly symmetric graph collisions can merge reference entries. Probe agreement is not proof of functional equivalence.

CRUX rotates output prediction, inverse input and program induction. OMEGA6 rotates its six families and uses JSON for polygon proposals too. Trip compiles a route, durations, anchors and extra flights into an itinerary. RobustFill compiles restricted DSL expressions, with four visible and four generated hidden examples. Neither uses held-out cases for training. Use an existing private installation of the verified data directory and ExeDec dependency. Model, data, raw logs and checkpoints are deliberately excluded from this repository.

## Execution

Set INA_BENCH to crux, knights, erdos, omega6, trip or fill and INA_SCHEME to independent or window. GPU, MODEL and RUN_ROOT must identify the intended single GPU, local base and distinct run path.

```bash
python verify_sets.py
bash launch_set.sh "$GPU" "$MODEL" "$RUN_ROOT" trial 2
python verify_sets.py --checkpoint "$RUN_ROOT/trial"
bash launch_set.sh "$GPU" "$MODEL" "$RUN_ROOT" formal 0
```

Start formal training after inspecting trial throughput and verification. Formal and trial outputs use separate directories. Reusing the formal path resumes the latest compatible checkpoint. State includes memory, next ancestors, per-adapter optimizer, sampling counters, pending evaluation and RNG state. Greedy testing occurs at initialization, the first complete round crossing each 1,024-group boundary, and termination. Report the mean of the three scores on the same held-out questions. Trial counts and evaluations never enter the formal curves.
