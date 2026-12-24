# PushObj main results

Run these commands from `software/` with Python 3.10 or later.

```sh
python scripts/summarize.py
python -m unittest discover -s tests -p "test_summary.py"
```

Both commands work with the standard library. To reproduce the 95% confidence
intervals as well, use an environment with NumPy (verified with 1.26.4).

```sh
python scripts/summarize.py --bootstrap
```

The interval test runs automatically when NumPy is installed. These commands
read archived counts offline. They need no checkpoints, simulator, GPU or
network access. Recomputing these statistics does not rerun the policies.

## What the files contain

- [streams.csv](streams.csv) contains the main batch of PushObj evaluations.
  The first four methods contribute 60 streams from the four-method comparison.
  The CoTTA-style world model contributes 15 streams from a separate evaluation
  on the same shape and seed grid. Each row records the batch, object shape,
  seed, method, successful episodes and total episodes. A stream consists of
  30 consecutive episodes with a limit of 30 MPC decisions per episode.
- [paired.csv](paired.csv) contains the seven original contrasts at full
  precision. Tests check recomputed statistics against this reference.
  The summary script reads only the stream counts.

The script requires exactly one row per method, shape (`I`, `small_tee`,
`square`) and seed (100, 200, 300, 400, 500). Each method contributes 450
episodes across 15 streams. SR@30 is the percentage of successful episodes.
The matched table covers only the primary protocol. Its 450 episodes per
method cover 423 distinct tasks, defined by shape and physical start and goal
states. Figure 3(c) in r3 also shows a separate 90-episode batch. It excluded
tasks sampled with seeds 100 and 200 and reused evaluation seed 100. Six tasks
overlap the full five-seed primary batch (two per shape), leaving 84 new tasks.
The historical combined analysis counts 540 episodes and 507 distinct tasks
per core method. This script excludes the additional batch, the combined
totals, timing measurements and ablations.

## Paired inference

Each contrast subtracts method B from method A within each of the 15
shape–seed blocks. The reported difference is the mean of the paired
success-rate differences in percentage points. The two-sided exact test
enumerates all 32,768 sign assignments, including ties. The bootstrap samples
five paired blocks with replacement within each shape for each of 10,000
replicates, then takes the 2.5th and 97.5th percentiles. Both procedures keep
episodes from a stream together.

Holm correction is applied independently to the two archived families.
The bootstrap resets NumPy's `RandomState` to the indicated seed for each
contrast.

| Family | Comparisons (A minus B) | Bootstrap seed |
| --- | --- | --- |
| Four methods | Reset − Frozen, Persistent − Reset, CUG − Persistent, CUG − Reset | 20261110 |
| CoTTA-style WM | CUG, Persistent and Reset each compared with CoTTA-style WM | 20261111 |

For example, CUG has 193 successes and Persistent has 168. Their difference
is +5.56 percentage points (95% interval +1.33 to +10.00). The exact two-sided
p-value is 0.04785 and the four-contrast Holm-adjusted p-value is 0.09570.
It exceeds the 0.05 threshold after adjustment. CUG trails Reset by 0.89
percentage points in the same batch. Other comparison families can yield
different adjusted p-values for the same pair.
