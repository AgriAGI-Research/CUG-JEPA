# PushObj evaluation and analysis

Run all commands from `software/`. The main result is Table 1 of the anonymous draft. The [result files](results/README.md) and analysis commands are usable without the web page or manuscript.

## Recompute the archived results locally

```sh
python scripts/summarize.py
python -m unittest discover -s tests
```

With NumPy installed, `python scripts/summarize.py --bootstrap` adds confidence intervals. These commands use the [archived streams](results/streams.csv). They do not start a simulator. See [paired inference](results/README.md) for the two correction families and bootstrap seeds.

## Run the planner

Set up a separate evaluation environment and local inputs using [ENVIRONMENT.md](ENVIRONMENT.md). The following examples **start full evaluations**. Replace `/path/to/assets` with the directory containing `data/` and `checkpoints/`. Use a new output directory for each command.

One 30-episode CUG-JEPA stream on the I shape with seed 100

```sh
python scripts/evaluate.py --assets /path/to/assets --output outputs/example --shape I --seed 100 --method cug
```

All 75 streams in sequence, followed by a summary of the new counts

```sh
python scripts/evaluate.py --assets /path/to/assets --output outputs/main --all
python scripts/summarize.py outputs/main/streams.csv --bootstrap
```

The launcher verifies the expected checkpoint, Hydra file and requested target files against [assets.sha256](configs/assets.sha256). Each stream runs in a fresh process, with tracking disabled and OMP, MKL and OpenBLAS thread counts set to four. `plan.planning_main` seeds the run and selects the first visible CUDA device when available. The worker writes the effective configuration before loading the model. Preserve the trusted Torch Hub cache and record hardware and library versions when comparing runs.

The output directory contains a subdirectory per stream, including `resolved_config.json`, `per_iter_logs.json` (one JSON object per line), `planner_result.json` and `completed.json`. Logs can contain local paths. The launcher stops on error and writes `streams.csv` only after the requested streams finish. If all 75 jobs completed but aggregation was interrupted, `python scripts/collect.py outputs/main` reconstructs a missing CSV. The summary script rejects incomplete matrices, including a single-stream CSV.

## What changes across methods

| Configuration | Adaptation during the stream |
| --- | --- |
| [frozen](configs/frozen.json) | Zero update steps |
| [reset](configs/reset.json) | Reset adaptation at each episode |
| [persistent](configs/persistent.json) | Keep adapted weights across episodes |
| [cug](configs/cug.json) | Keep weights, use uncertainty weighting, Fisher regularization and conditional encoder-head resets |
| [cotta_style_wm](configs/cotta_style_wm.json) | Student updates with an EMA teacher for planning, 32 augmented views and stochastic restoration |

The [matrix](configs/matrix.json) crosses I, small tee and square with seeds 100, 200, 300, 400 and 500. Each method file holds the shared settings verified against its 15 archived resolved configurations. The launcher supplies the selected seed, checkpoint directory, shape-specific target path and output directory. The CoTTA-specific defaults are in [cotta_wm.py](src/cotta_wm.py).

## Protocol and source map

- [Input selection](src/plan.py) samples 30 target segments without replacement using the selected seed. The first observation is clean. The [condition scheduler](src/planning/corruption_scheduler.py) advances every 100 actual MPC decisions through blur, 1% and 5% salt-and-pepper noise, then darkness. After two cycles, any remaining steps use clean feedback. Early success shortens a stream.
- [CEM](src/planning/cem.py) uses a 25-step horizon, 200 candidates, 30 elites and 10 optimization iterations. Each MPC decision executes five actions. The online endpoint counts the first success within 30 decisions. Final clean action replay is a separate diagnostic.
- [Adaptation](src/planning/adajepa.py) and the [MPC hooks](src/planning/adajepa_mpc.py) implement recent-five replay, predictor and encoder updates, and conditional restoration. The CUG settings use ten Monte Carlo samples, a 0.05 weight cutoff, Fisher coefficient 10 and a 20-iteration reset cooldown. The [drift detector](src/planning/drift_detector.py) combines entropy and a feature-distribution discrepancy.
- [q2_planner.py](src/q2_planner.py) logs the four original methods. [q8_planner.py](src/q8_planner.py) routes planning and evaluation through the teacher for the matched CoTTA-style comparison. [collect.py](scripts/collect.py) checks the episode order and stopping rule when counting online successes.

## Scope of validation

The 75 archived logs were recounted and compared with the five-method table. Offline statistics and their unit tests were checked. The portable launchers and dependency list have not undergone a fresh end-to-end model run. Small differences in the simulation, Torch Hub sources and device kernels can affect the trajectory.

This package targets the matched SR@30 evaluation. It omits pretraining, unrelated environments, cluster management and the separate diagnostic suites. The project page provides additional summaries for those studies. See [third-party sources](THIRD_PARTY.md) before redistribution.
