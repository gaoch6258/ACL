# INA V1–V6

Each experiment starts from Qwen3-4B-Base and uses three independent rank-16 adapters on one GPU. Each round finishes 12 initial groups and 48 revision groups at G=8 before any update. The 500 rounds have 30,000 groups. Evaluation uses greedy U24 at zero, on crossing each 1,024 groups, and at the end.

| Arm | Attribution | Quality | Adapter roles |
|---|---|---|---|
| V1 | independent draft comparison | 4p(1−p) | cyclic |
| V2 | matched revision | 4p(1−p) | cyclic |
| V3 | independent draft comparison | reasoning gap | cyclic |
| V4 | matched revision | reasoning gap | cyclic |
| V5 | matched revision | reasoning gap | fixed |
| V6 | matched revision | 4p(1−p) | fixed, CRUX and OMEGA6 only |

With matched revision, four source problems are paired with four drafts. Each draft receives one autonomous rewrite and three rewrites with a source plus the reviser's own solving experience. A fresh permutation assigns the autonomous cells, one per row and column. The source reward averages the three differences against the corresponding autonomous cells scored by the same solver. This estimates the value of providing that source and experience over self-revision. It does not measure a causal improvement in the solver after training.

The inspirer receives the delayed contrast scaled by previous RMS, with rejected and copied items penalized. Tied sets carry no delayed signal. The reviser earns absolute quality adjusted for validity, copying and overlap. For mixed groups the reasoning gap subtracts the success fraction of four immediate-answer probes from the ordinary solve rate. Other groups have zero gap. Probe compute is extra and excluded from the 30,000 training groups.

Cyclic agents use normalized gradients with shares 0.25/0.25/0.50 for inspiration, revision and solving. Fixed roles train A only on inspiration, B only on revision and C only on solving. B drafts 12 additional unsolved proposals and solves the 12 source groups without updating on those answers. C trains on 48 groups. Report C only for fixed roles, the three-agent mean for cyclic roles. Log tokens, times and role norms alongside accuracy because per-adapter exposure and compute differ.

The launcher gates every run on a separate three-round trial with repeated 32-item zero checks per split, a process restart after round one, finite updates, nonzero gradients for all roles, cold throughput, and verified local and remote checkpoint digests. The inference engine uses stock Qwen3 in vLLM 0.8.5.post1 V0, BF16, TP1, no prefix caching, 24 sequences and context length 4096. Reject inadequate block capacity before serving. Any scheduler preemption aborts the run before committing the affected update or score.
