# INA exploration trials

Use launch_native.sh with E1 through E6. Isolate every run and its trial. All gates from the seven-arm release are mandatory. A trial repeats the initial U24 subset, restores across processes and trains 180 groups. Any preemption aborts. Only formal evaluations enter the curves.

E1 through E3 import one pinned V6 CRUX state after the pilot. Set INA_FORK_PT and INA_FORK_SHA to a read-only copy and its SHA256. Resume all three optimizers, adapters, history, sampling counters and RNG. Each branch ends at 30,000 total groups. The inherited prefix belongs to V6. E1 retains V6. E2 changes only B proposal sampling to temperature 1.0. E3 uses independent 85 percent vocabulary retention per B draft batch or edit matrix. All siblings, self edits and retries share the batch mask. Protect syntax and numeric fallback. As in VD, update with full model logits. Solver sampling and evaluation stay fixed.

E4 and E5 start from Qwen3-4B-Base with seed 17 for 30,000 groups. Compare with the original cold-start V6. Direct uses the regular success rate minus the four immediate responses' success rate on each mixed edit, zero on the extremes. Both B and the paired future comparison use this value. E5 adds the better pilot exploration mechanism. Run python explore.py TRIAL_DIR on both passed E2 and E3 pilots. Set INA_E5_WINNER to the higher score (E2 for a tie). The score counts effective distinct operation sequences with both a completed hit and a completed miss per pilot training hour. This short pilot ranks throughput and exploration, not final accuracy.

E6 starts from the same base on Knights using V2 rotation. Standardize only B's four valid edits together. Each trained reject receives an independent advantage of minus one. All other objectives stay fixed.
