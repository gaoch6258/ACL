# CRUX 4B interventions

Use the original 5047c37 F4 native cache and clean source release, one visible GPU per process.
Launch G4 or G16 with `bash launch_paper.sh GPU ARM ABSOLUTE_NEW_ROOT`. Use the same
command for R76ND (periodic B, future off), R76FB (freeze B, future on) or R76FBND
(freeze B, future off) with a fourth argument pointing at the completed original
CRUX 4B F4 formal/pins/r76 directory. Each run gets a separate paper29/ARM subdirectory.
The original F4 is the fourth cell (periodic B, future on). Hold its checkpoint fixed.
Only the new rounds count as fresh work. All runs finish at 30,000 total solve groups.
For G4/G16 both B and C use the new group size. Report the separate rollout budgets
and compare curves at equal sample counts as well. Eval stays U24. No other training
arm or benchmark is supported here. Use config.paper_arm for dispatch and monitoring.
Gates at +1, +3, +10 are part of formal training and validate both copies of the checkpoint.
