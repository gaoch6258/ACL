# INA on Knights and OMEGA6

Use the environment described in README.md and local benchmark files under data/. Keep each scheme and benchmark in a separate output root. The CRUX runs on the earlier commit retain their own code and checkpoints.

```bash
python verify_tasks.py data
export INA_BENCH=omega6 INA_SCHEME=independent
bash launch_ina.sh 0 /path/to/model /runs/omega6/independent trial 1
bash launch_ina.sh 0 /path/to/model /runs/omega6/independent formal 0
```

Select omega6 or knights and independent or window. Verify each trial before starting a fresh formal run. The last argument is an absolute round limit for trials. Formal training runs until all 30,000 or 29,997 groups are complete. Test every 1,024 groups at the first full round boundary. For each adapter evaluate Knights on 500 tasks, OMEGA6 separately on 600 ID and 300 OOD tasks. Keep both ID and OOD histories. Solver completions use the benchmark limit of 2,048 tokens. G=8, three adapters, one update per adapter per round, reward rules and group accounting are described in INA.md and WINDOW.md.

Knights proposals describe the statements of 3–7 people in signed logic. We require a unique solution by enumeration, reuse the Knights grader, and seed the window protocol with one three-person instance.

OMEGA6 rotates the target family each round through gcd, factors, det, rank, linear2 and polygon. The first five use the original JSON grammar. Polygon uses the original letter choices with the same action mask in generation and training. All agents see the same polygon menu in a round. The window starts with a single GCD task. An inherited problem retains its exact original family and parameters, including the polygon menu. Agents solve it before adapting their proposal to the current target family. Thus both members of each comparison share the new family and the same evaluator. This protocol allows cross-family inheritance. The six families need not have exactly equal counts.
