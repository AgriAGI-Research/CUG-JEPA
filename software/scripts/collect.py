"""Read completed PushObj feedback logs without importing model code."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = json.loads((ROOT / "configs/matrix.json").read_text(encoding="utf-8"))
FIELDS = ("batch", "shape", "seed", "method", "successes", "episodes")


def count_successes(path):
    """A stream ends each episode at the first success or at step 30."""
    episode, next_step, successes = 0, 1, 0
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            row = json.loads(line)
            if (episode >= 30 or row["sample_idx"] != episode or row["step"] != next_step
                    or type(row["success"]) is not bool):
                raise ValueError(f"Unexpected feedback at {path}, line {line_number}")
            if row["success"] or next_step == 30:
                successes += int(row["success"])
                episode += 1
                next_step = 1
            else:
                next_step += 1
    if episode != 30:
        raise ValueError(f"Incomplete stream in {path} ({episode}/30 episodes)")
    return successes


def stream_id(shape, seed, method):
    return f"{shape}_{method}_seed{seed}"


def jobs():
    for shape in MATRIX["shapes"]:
        for seed in MATRIX["seeds"]:
            for method in MATRIX["methods"]:
                yield shape, seed, method


def write_counts(directory, selected):
    rows = []
    for shape, seed, method in selected:
        folder = directory / stream_id(shape, seed, method)
        info = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
        count = count_successes(folder / "per_iter_logs.json")
        if (info["shape"], info["seed"], info["method"], info["successes"]) != (
                shape, seed, method, count):
            raise ValueError(f"Inconsistent completion record in {folder}")
        rows.append(("main", shape, seed, method, count, 30))
    with (directory / "streams.csv").open("x", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(FIELDS)
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect the full 75-stream output after evaluation.")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    write_counts(args.directory, jobs())
