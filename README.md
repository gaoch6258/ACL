# [方案 A · 共同祖先与交叉改题](WINDOW.md)

# [Inspire the Next Agent · CRUX 单卡训练与方案](INA.md)

# Direct self-training

Each run starts from Qwen2.5-3B-Instruct and trains one LoRA adapter on 60,000 Solver question groups. The Proposer generates exercises online. For a group with both correct and incorrect answers among eight samples, four additional direct answers estimate how often the model succeeds without an explicit reasoning trace. The Proposer score is `4p(1-p)(1-p_direct)` before duplicate penalties. Probe answers are excluded from Solver updates.

## Runtime

Use a Linux CUDA environment with PyTorch 2.5.1, vLLM 0.7.3, Transformers 4.47.1, PEFT 0.14.0, NumPy 1.26.4, PyYAML, NetworkX 3.4.2 and SymPy 1.13.1. The launcher requires Bash and flock. Set up a local Hugging Face model directory and an untracked `data/` directory. A symlink to a read-only data directory also works.

| Task | Required paths under data/ | Evaluation size |
|---|---|---|
| Knights | knights/test.jsonl | 500 |
| Erdős | erdos/test.jsonl | 296 |
| CRUX | crux/test.jsonl | 800 |
| OMEGA6 | test_in.jsonl and test_out.jsonl in each of the six directories below | 600 ID and 300 OOD |

OMEGA6 directories are `omega`, `arithmetic_list_prime_factors`, `arithmetic_matrix_determinant`, `arithmetic_matrix_rank`, `algebra_linear_equation` and `geometry_polygon_color`. Each family receives exactly 10,000 training groups.

## Run

```bash
python check.py
bash launch.sh /absolute/path/to/Qwen2.5-3B-Instruct /absolute/path/to/runs
python status.py /absolute/path/to/runs
```

The check uses scripted generation and simulated workers. It validates the data layout, global groups, answer archives and checkpoint round trip. Real GPU execution additionally requires NCCL and sufficient shared memory.

The default device pairs are 0–1 for Knights, 2–3 for Erdős, 4–5 for CRUX and 6–7 for OMEGA6. Each pair shares four global roots per full round and one optimizer update per root. Use a new output path for fresh training. Reusing an output path resumes its latest checkpoint. For example, set `ONLY=crux` to start only CRUX. Run the same commit and settings on resume. The launcher overrides YAML defaults for training memory, checkpoints, and evaluation intervals.

A run is complete when its DONE file is written after final evaluation. Check the reported question count, last evaluation and checkpoint before using results. No model files, datasets, experiment logs or run outputs are included.

### Optional throughput path (vLLM 0.7.3, PyTorch 2.5.1)

Set `RSI_TOKEN_ONLY=1` to skip the unused incremental vLLM text output. Token IDs
are still decoded by Policy. Set `RSI_REUSE_BATCH=1` to share the padded inputs
between reference and policy passes and batch independent LoRA tensor operations.
`RSI_FIXED_SETTINGS=1` stops on OOM instead of changing the training configuration.
Run `python check_fast.py` to test gradient operations and call recovery.

New checkpoints store each rank's generation counter. For a clean **single-launch**
legacy run only, set `RSI_IMPORT_DIRECT_CALLS=1` after verifying the complete round
and evaluation history and a clean stop. This import assumes four roots, G8,
separate probe RNG, archived full evaluations and the original rank layout.
Do not import a legacy run with retries, manual evaluations or pending evaluations.
