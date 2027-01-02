# Train³ recursive CRUX / Erdős runs
Use the same 4B Base native v16 local cache as F4. From a fresh checkout run
`bash launch_triangle.sh GPU BENCH ABSOLUTE_JOB_DIR T4` or T5/T6 with NATIVE_ENV set.
Use distinct persistent dirs for each pair. Do not resume legacy N4/N5/N6.
One seed (17), separate adapters, U24, G8, 3 width-4 panels. Test final role at
zero, multiples of 1024 groups crossed at round boundaries, before/after 30k,
and 500 rounds (24k final Solver groups). Record last complete round <=30k separately.
Stage widths: T4 12/36/48, T5 12/24/36/48, T6 12/21/30/39/48. Totals 48000,60000,75000.
C is the terminal adapter internally. B1...B4 are sequential, independently
drafting Trainers. All middle adapters follow F4 freeze schedule. T3 uses F4 directly.
Routes specify first active depth per cell, 0 = includes A. Each new author
attempts all incoming cells before using their own evidence to revise a fixed
column draft. A self cell sees neither a source nor any solve history from this round.
Score every path with C. For author d subtract the terminal score of the same
column's path starting at d+1. T6 uniformly drops one of four cuts per column
without replacement per panel. Use inverse inclusion weights 4/3 on full and
3/2 on already-cut paths, skip missing contrast terms. No gradients through controls.
Gate tied gains by panel for sparse intermediate authors. Use separate lagged RMS,
copy and invalid penalties. The last Trainer uses original F4 quality and row advantages.
Acceptance checks R1/R3/R10 are part of formal training. Check coverage, U24 preemptions,
per-role norms, actual checkpoint hashes, and 800/296 test set. HOLD stops at safe boundary.

## Extending the same protocol to Knights and OMEGA
Use separate new job roots knights-T4 .. knights-T6 and omega6-T4 .. omega6-T6.
Do not replace the code used to resume prior runs. Knights uses the 500-item
BaseKnights test and E3 for intermediate authors. For each topic the previous
terminal panel supplies paired replay drafts as in F4. All edits in one column
use identical name seeds. OMEGA rotates all six families, assigning each draft's
structural quota to every matched edit. Evaluate test_in only (600 items).
The aggregate stays at agents.C. The six 100-item splits are in agents.C.families.
