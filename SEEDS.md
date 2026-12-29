# F4 replication

Use a clean checkout per release and the original native F4 cache and environment.
Run `bash launch_seed.sh GPU BENCH ABSOLUTE_NEW_ROOT SIZE SEED` for each independent replica.
SIZE is 4 or 8. BENCH is knights, crux, erdos or omega6. The planned seeds are
17 (existing production run), 117, 217 and 317. Leave the original run on its original release.
Never mix source trees in an output directory. A new replica starts directly in formal mode.

The macro schedule, held-out splits, evaluation sampling seed, U24 and Python hashing
are fixed. Role initialization, training requests, proposal order, historical sampling,
name rendering and vocabulary masks follow the training seed. Record the exact SHA,
replica.json, config.json, R0 per-example signature, LoRA digests, update counters,
RNG states, preemption counters and the final score at 30k for each seed.
Stop at a safe checkpoint on zero-step signature mismatch or preemption and investigate.
Never select a seed or checkpoint by test accuracy.

CPU regression (synthetic sampler with real training environments):
`PYTHONPATH=. python tests/check_seed.py /path/to/original/checkout`.
This checks s17 agreement, split replay and training stream separation.
GPU kernels and model updates need a separate in-training check.
