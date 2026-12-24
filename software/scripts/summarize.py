"""Recompute the PushObj main table and paired tests from archived counts."""

import argparse
import csv
import itertools
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parents[1] / "results" / "streams.csv"
SHAPES = ("I", "small_tee", "square")
SEEDS = (100, 200, 300, 400, 500)
BLOCKS = tuple(itertools.product(SHAPES, SEEDS))
METHODS = ("frozen", "reset", "persistent", "cug", "cotta_style_wm")
EPISODES = 30
FAMILIES = (
    (20261110, (("reset", "frozen"), ("persistent", "reset"),
                ("cug", "persistent"), ("cug", "reset"))),
    (20261111, (("cug", "cotta_style_wm"), ("persistent", "cotta_style_wm"),
                ("reset", "cotta_style_wm"))),
)


def read_counts(path):
    """Validate the complete main batch and align all methods to the same blocks."""
    expected = set(itertools.product(BLOCKS, METHODS))
    counts = {}
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = {"batch", "shape", "seed", "method", "successes", "episodes"}
        if set(reader.fieldnames or ()) != columns or len(reader.fieldnames) != len(columns):
            raise ValueError("Expected the six columns in results/streams.csv")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"Malformed row on line {line}")
            key = ((row["shape"], int(row["seed"])), row["method"])
            if row["batch"] != "main" or key not in expected:
                raise ValueError(f"Unexpected batch or stream on line {line}")
            if key in counts:
                raise ValueError(f"Duplicate stream on line {line}")
            successes = int(row["successes"])
            if int(row["episodes"]) != EPISODES or not 0 <= successes <= EPISODES:
                raise ValueError(f"Invalid counts on line {line}")
            counts[key] = successes
    if expected - counts.keys():
        raise ValueError(f"Missing {len(expected) - len(counts)} streams")
    return {m: [counts[block, m] for block in BLOCKS] for m in METHODS}


def main_table(counts):
    for method, values in counts.items():
        episodes = len(values) * EPISODES
        successes = sum(values)
        yield method, len(values), successes, episodes, 100 * successes / episodes


def exact_p(differences):
    """Two-sided sign-flip test. Equal denominators allow exact integer ties."""
    cutoff = abs(sum(differences))
    hits = 0
    for signs in itertools.product((-1, 1), repeat=len(differences)):
        signed = sum(s * d for s, d in zip(signs, differences))
        hits += abs(signed) >= cutoff
    return hits / (2 ** len(differences))


def bootstrap_ci(differences, seed):
    """Match the archived RandomState draws in replicate, shape, seed order."""
    import numpy as np

    rng = np.random.RandomState(seed)
    draws = rng.choice(len(SEEDS), size=(10000, len(SHAPES), len(SEEDS)))
    draws += np.arange(len(SHAPES))[None, :, None] * len(SEEDS)
    means = np.asarray(differences)[draws].mean(axis=(1, 2))
    return np.percentile(means, [2.5, 97.5]) * 100 / EPISODES


def comparisons(counts, bootstrap=False):
    for seed, pairs in FAMILIES:
        rows = []
        for a, b in pairs:
            diffs = [x - y for x, y in zip(counts[a], counts[b])]
            row = dict(a=a, b=b, paired_flows=len(diffs), exact_p=exact_p(diffs),
                       delta_pp=100 * sum(diffs) / (EPISODES * len(diffs)))
            if bootstrap:
                row["ci_low_pp"], row["ci_high_pp"] = bootstrap_ci(diffs, seed)
            rows.append(row)

        # Apply Holm within each of the two original comparison families.
        adjusted = 0.0
        for rank, row in enumerate(sorted(rows, key=lambda r: r["exact_p"])):
            adjusted = max(adjusted, min(1.0, row["exact_p"] * (len(rows) - rank)))
            row["holm_p"] = adjusted
        yield from rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--bootstrap", action="store_true",
                        help="Include stratified 95%% intervals (requires NumPy).")
    args = parser.parse_args()
    try:
        counts = read_counts(args.csv)
        rows = list(comparisons(counts, args.bootstrap))
    except ImportError as exc:
        parser.error(f"{exc}. Install NumPy or omit --bootstrap.")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    print("Method           Streams   Successes/Episodes    SR@30")
    for method, runs, successes, episodes, rate in main_table(counts):
        print(f"{method:<16} {runs:>7}   {successes:>9}/{episodes:<8}  {rate:5.2f}%")
    print("\nA minus B                         Delta (pp)   Exact p    Holm p"
          + ("     95% CI (pp)" if args.bootstrap else ""))
    for row in rows:
        pair = f"{row['a']} - {row['b']}"
        ci = (f"   [{row['ci_low_pp']:.2f}, {row['ci_high_pp']:.2f}]"
              if args.bootstrap else "")
        print(f"{pair:<33} {row['delta_pp']:>+10.2f}   {row['exact_p']:.5f}    "
              f"{row['holm_p']:.5f}{ci}")


if __name__ == "__main__":
    main()
