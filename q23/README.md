# Q23 single GPU baselines

Run `python q23/prepare_panels.py /path/to/data` from the repository root. This builds and verifies all four sealed evaluation panels locally. Keep all panel JSON files and run directories outside version control. Use the same Python stack and the same verified model files for base and training evaluations.

Start each process in the q23 directory. Do not prepend the parent RSI tree to PYTHONPATH. The q23 subdirectory has its own pinned learner.

- Set GB_Q23 to 4 for vd or 8 for gate (SoC), GB_LORA=1, GB_MODEL to the absolute path of the appropriate Qwen3 Base model, GB_OUT to a distinct absolute writable run directory, VLLM_USE_V1=0, PYTHONHASHSEED=17, CUDA_VISIBLE_DEVICES to a single assigned device. Only set Q23_COMPAT for a compatible legacy vLLM without native Qwen3.
- Use `python -u base.py BENCH` for bare-model evaluation in a separate output directory. BENCH is knights, crux, erdos or omega6.
- Use `python -u online.py METHOD BENCH --smoke` for an isolated trial. Confirm nonzero gradients, correct mask application for VD, checkpoint recovery and held-out evaluation before formal training. Smoke mode alone does not run a complete evaluation.
- Use `python -u online.py METHOD BENCH` with a separate formal directory. A restart with exit status 75 must resume the same run from its verified checkpoint. Do not start concurrent writers. Keep snapshots separately before the next rotation.
- Run model-generated program verification in an isolated environment with no outbound network, no secrets and read-only model/data mounts.
