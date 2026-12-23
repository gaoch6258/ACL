# Q23 single GPU baselines

Run `python q23/prepare_panels.py /path/to/data` from the repository root. This builds and verifies all four sealed evaluation panels locally. Keep all panel JSON files and run directories outside version control. Use the same Python stack and the same verified model files for base and training evaluations.

Start each process in the q23 directory. Do not prepend the parent RSI tree to PYTHONPATH. The q23 subdirectory has its own pinned learner.

- Set GB_Q23 to 4 for vd or 8 for gate (SoC), GB_LORA=1, GB_MODEL to the absolute path of the appropriate Qwen3 Base model, GB_OUT to a distinct absolute writable run directory, VLLM_USE_V1=0, PYTHONHASHSEED=17, CUDA_VISIBLE_DEVICES to a single assigned device. Only set Q23_COMPAT for a compatible legacy vLLM without native Qwen3.
- Use `python -u base.py BENCH` for bare-model evaluation in a separate output directory. BENCH is knights, crux, erdos or omega6.
- Use `python -u online.py METHOD BENCH --smoke` for an isolated trial. Confirm nonzero gradients, correct mask application for VD, checkpoint recovery and held-out evaluation before formal training. Smoke mode alone does not run a complete evaluation.
- Use `python -u online.py METHOD BENCH` with a separate formal directory. A restart with exit status 75 must resume the same run from its verified checkpoint. Do not start concurrent writers. Keep snapshots separately before the next rotation.
- Run model-generated program verification in an isolated environment with no outbound network, no secrets and read-only model/data mounts.

## Isolated P0 runs

Use the q23-p0-1224 tree in a fresh directory. Do not resume a legacy run in this tree. Keep GB_LORA=1, original base, budget, evaluation, sandbox and data provenance. Run python check_p0.py from q23 with the training environment first.

* online.py gate knights now uses soc.py, not legacy arms.gate. It uses the current model to bootstrap distinct executable tasks (target 32, abort below 8), two prompts with 16 proposals each, independent G=8 difficulty estimates with reward 1-p for executable tasks, per-prompt proposer normalization and separate solver batches drawn using max_new from a checkpointed FIFO. Training remains G=8 binary environment reward for matched-budget LoRA. The seed size, role sampling and training budget should be disclosed for paper comparisons.
* online.py vd BENCH reads VD_VOTES=8, 9 or 10. Use VD_VOTES=10 VD_PAIRED=1 only with --smoke to measure acceptances using the first 8, 9 or all 10 of the same sampled answers. Inspect detail.curriculum.ballot.paired. The 0.3–0.7 window admits counts 3–5, 3–6 or 3–7 respectively. Keep the solver training group at eight. The proposer gets the nonnegative difficulty minus repetition score on valid problems. VD_EARLY=1 optionally short-circuits certain rejects after floor(0.7*n)+1 identical answers in the second phase, with a tail batch for undecided candidates. Report the setting since it can change RNG streams. Leave it off without a measured benefit.
* For VD on Ant use MAX_SEQ=24, 48 or 96 in separate smoke directories. Inspect cost[].preemptions, throughput, and truncation. The V0 online evaluation scheduling limit remains 24. Prefix caching is off at every weight switch. Keep U24 as the independent final authority.
