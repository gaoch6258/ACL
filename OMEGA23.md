# OMEGA6 V2 and V3

Start after the previous evaluation processes have exited. The pair launcher takes a new absolute run root containing v2/model and v3/model links to the verified Qwen3-8B-Base archive. It uses reserved A800 cards 0 and 1, the existing local cache, and the usual asynchronous checkpoint mirror. Never run in a P0 directory.

Both arms use the same OMEGA6 P0 generator, seed 17, G=8, three LoRA adapters, 556 windows, 29,997 groups, and the same immediate reward. The first round uses the old GCD seed. Five new families start with two fixed training seeds each. Two second-generation children are sampled without ranking and kept for that family's next round, six rounds later. Memory and next roots are checkpointed. The last window needs no next roots.

V2 takes the difference between the two mean composite rewards. V3 takes the difference between the two means of 4p(1-p). Both retain the ordinary copy, overlap, and similarity terms for the immediate advantage. Each group of four shares the future term. No extra solver calls. No test input enters the parent bank.

The online holdout temporarily caps the V0 scheduler at 24 and checks the preemption counter. The original rollout cap is restored even after an error. This online compatibility-stack evaluation is distinct from native U24. Use the same protocol for score comparisons.

Run verify_omega23.py for the synthetic check. launch_omega_pair.sh starts isolated six-round tests, reloads both checkpoints and exercises the first non-seed parents in round seven. Each must pass the integrity, gradient, signal, arm, coverage and 320 groups/h checks before either official launch. Speed excludes startup, evaluation and checkpoint publication. The formal directories start independently from Base. On interruption use the established scale.sh resume entry for that arm with INA_OMEGA_VERSION set to v2 or v3.
