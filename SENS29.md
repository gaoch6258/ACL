# CRUX 4B F4 sensitivity

Use a private fresh run root and the same Qwen3-4B-Base native V0 environment as paper29.
Run bash launch_sens.sh GPU ARM ROOT [PIN]. For B1/B16/B40, PIN is the absolute
5047c37 F4 formal/pins/r76 directory. All three arms must share its verified SHA.
The run directory is ROOT/sens29/ARM. Do not use another task's RUN_ID.
F4L4 takes no pin and starts from zero. All runs use 500 absolute rounds and
30,000 solve groups including any inherited 4,560 groups. Do not pool inherited
evaluation points as independent observations.

The B arms open the first 1, 16, or 40 steps of each cycle beginning at R77.
The last cycle has 24 steps. Total B update opportunities are 51, 216 and 464.
F4L4 uses F4's original 84-step B cadence, multiplying normalized non-copy
future advantages by four without rescaling penalties or the RMS accumulator.
The nominal multiplier is not an optimizer-step multiplier.

Each run uses native U24 training and evaluation with the existing capacity and
zero-preemption assertions. Acceptance checks occur at +1/+3/+10 of formal work.
Verify the first opening at R77 and B1 freeze at R78, B16 at R93, then R117
reopening of both. B40 must stay enabled. Use C evaluation at Q5160 after the fork.
