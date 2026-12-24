# 62910580 8B SoC v2 CRUX preparation

Run ID is `q23-8b-gate2-crux-ppo`. The node-local root is
`/tmp/gch-rsi-cache-0/work/q23-8b-gate2-crux-ppo`. The durable root is
`/ossfs/gch-q23-62910580/runs/q23-8b-gate2-crux-ppo`. The previous
`q23-8b-gate-crux` run remains a separate experiment. No checkpoint can
be restored across these roots.

The existing SoC generator measures difficulty with eight independent
responses and uses a new group of eight for the learner. It uses the
executable CRUX validator and the FIFO pool capped at 16,384 entries,
rank-16 LoRA, seed 17, and 30,000 solver groups. The snapshot PPO objective
is inherited from the 4B validation branch. CRUX keeps its original 512
response cap and 1,024-group evaluation interval. The 800-item evaluation
requires a complete result, V0 concurrency 24, no KV preemption, and
restoration of the training limit before publishing the aggregate.

`bash q23/launch_soc8_crux.sh audit` runs CPU-only admission and syntax
checks. The trial and formal stages are separate invocations. The trial
launches one bounded process, saves a checkpoint, and resumes in another
process to confirm restart, finite and nonzero solver/proposer signals,
mixed groups, valid proposals, throughput, and the 800-item eval24
path. It does not enroll or launch formal training.

For a future authorized launch, use a clean checkout of the approved
commit. Card 5 must be idle after `q23-8b-vd2-crux` reaches formal DONE,
and its existing reservation must have been handed off to this run.
The launcher takes the existing GPU lock and its own runner lock. Its
`handoff-8b.json` must state the approved stage (`trial` or `formal`),
host 62910580, GPU 5, run ID, commit, and predecessor. Example fields are
`host`, `gpu`, `id`, `commit`, `stage`, and `predecessor`.

Formal also requires the durable trial PASS and eval24 proof from the
same commit. An independently verified `accepted-4b.json` must contain
`base` equal to `Qwen3-4B-Base`, `bench` equal to `crux`,
`revision` equal to `soc-exec-hard-v2-ppo`, `seed` equal to 17,
`validated_questions` of at least 2,000, and `stable` equal to true.
This is handoff evidence supplied by the 4B run owner.

Checkpoints are written locally and mirrored asynchronously in the node.
The durable latest pointer is updated only after checkpoint SHA-256
verification and the matching round record have reached durable storage.
On a normal segment exit the launcher verifies local and durable state
before resuming. A failed stage exits with a durable failure marker.
