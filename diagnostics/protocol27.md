# Erdős offline probes

Use the original 6f068d87 training files. Read-only adapters and task data stay in ACT. All three reports are separate from benchmark scores. Keep all cases including zero learning, partial solutions, truncation and retries. No selection on outcomes.

* Transfer compares H0, H1, H0F and H5 A adapters at each available R100–R500 pin. Use H0 R0 B, C, memory and no feedback for every candidate.
* Feedback compares H0 and H1 A with the same H0 R100 B, C, drafts and memory. Switch only the availability of the real previous same-family C summary. Estimate the difference between inspired and self edits under each prompt.
* Teaching uses the co-located H0F and H5 R100 A adapters on H0F R100 partners without feedback. Each block selects one randomly seeded inspired sibling and the self edit of every draft, before inspecting rewards. For each arm restore identical C adapter and Adam state, perform one update on 12 groups of eight, score the same 24 fresh graph questions before and after. Count zero updates. Report inspired minus self learning gain G and paired Q difference D. Retain per-question outcomes for paired uncertainty by graph family and block. This is a short-horizon probe, not a final test score.

Each condition uses four passes through all nine graph bands. Replay three blocks and reject inconsistent draws. Pin snapshots, check script and source hashes, report progress by completed blocks, and use fixed HF-PEFT sampling without paged KV. The first accepted block counts. No diagnostic data enters training.
