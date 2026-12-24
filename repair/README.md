# Single-GPU LoRA baseline repairs

These scripts build separate code directories from existing RSI runner releases. They require the original runner source and its pinned dependencies. No weights, datasets, outputs, or cluster credentials are included. Use a fresh destination for each build. The builder checks the source manifest, requires unique edit sites, compiles the new modules, and emits a module digest manifest.

```sh
python repair/build.py "$AZR_V2" az1 "$GZ2"
python repair/build.py "$AZR_V2" az2 "$GZ2" omega-structure
python repair/build.py "$AZR_V4" azE1 "$GZ2"
python repair/build.py "$GZ2" g3b "$GZ2"
python repair/check.py az1 az2 g3b "$LEGACY"
```

The AZR patch targets the domain adapters for CRUX, OMEGA6 and Erdős. Knights has a separate adapter. Fresh problems use eight probes for proposer reward. One independent answer per problem supplies solver gradients. The OMEGA6 variant includes a typed opening delimiter and checks all three proposer branches. The runner must perform a separate restart during smoke testing. Use fresh output directories for formal runs.

G-Zero uses six proposal updates and 2,000 raw pool draws per full cycle. It computes the median on valid scored candidates and generates hinted responses only for the lower half. It uses task-specific short-answer filtering and a phase reference for preference optimization. Truth checks follow the update and do not rank pairs. Smoke mode uses a reduced pool, so reported smoke throughput is only a launch check.

The optional legacy patch writes an isolated copy of an older G-Zero adapter with indexed cluster penalties. Run `python repair/legacy_share.py "$LEGACY/arms.py" new_arms.py` offline. It does not modify the deployed release.
