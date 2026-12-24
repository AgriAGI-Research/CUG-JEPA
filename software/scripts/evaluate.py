"""Run one PushObj stream or the exact five-method matrix in separate processes."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from collect import MATRIX, ROOT, count_successes, jobs, stream_id, write_counts

CONFIG = ROOT / "configs"
CHECKPOINT = Path("checkpoints/pushobj_shape_shift")


def target(shape):
    return Path("data/pushobj_eval") / f"val_{shape}" / "plan_targets.pkl"


def verify_assets(directory, shapes):
    expected = {}
    for line in (CONFIG / "assets.sha256").read_text(encoding="utf-8").splitlines():
        digest, filename = line.split("  ", 1)
        expected[Path(filename)] = digest
    required = [CHECKPOINT / "hydra.yaml", CHECKPOINT / "checkpoints/model_latest.pth"]
    required.extend(target(shape) for shape in sorted(shapes))
    for relative in required:
        hasher = hashlib.sha256()
        with (directory / relative).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                hasher.update(chunk)
        if hasher.hexdigest() != expected[relative]:
            raise ValueError(f"Asset differs from the research archive: {relative}")


def resolve(assets, folder, shape, seed, method):
    config = json.loads((CONFIG / f"{method}.json").read_text(encoding="utf-8"))
    config.update(seed=seed, saved_folder=str(folder),
                  eval_data_path=str(assets / target(shape)),
                  ckpt_base_path=str(assets / CHECKPOINT))
    return config


def run_stream(assets, folder, shape, seed, method):
    cfg = resolve(assets, folder, shape, seed, method)
    folder.mkdir(exist_ok=False)
    (folder / "resolved_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    os.chdir(folder)
    sys.path.insert(0, str(ROOT / "src"))
    import plan

    plan.planning_main(cfg)
    successes = count_successes(folder / "per_iter_logs.json")
    record = dict(method=method, shape=shape, seed=seed, episodes=30, successes=successes)
    (folder / "completed.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"{folder.name}: {successes}/30", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Root with checkpoints/ and data/")
    parser.add_argument("--output", type=Path, required=True, help="A new local directory")
    parser.add_argument("--shape", choices=MATRIX["shapes"])
    parser.add_argument("--seed", type=int, choices=MATRIX["seeds"])
    parser.add_argument("--method", choices=MATRIX["methods"])
    parser.add_argument("--all", action="store_true", help="Run 75 full streams sequentially")
    args = parser.parse_args()
    one = (args.shape, args.seed, args.method)
    if args.all and any(x is not None for x in one):
        parser.error("--all cannot be combined with a stream selection")
    if not args.all and None in one:
        parser.error("Supply --shape, --seed and --method together, or choose --all")
    selected = list(jobs()) if args.all else [one]
    assets, output = args.assets.resolve(), args.output.resolve()
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    verify_assets(assets, {job[0] for job in selected})
    output.mkdir(parents=True, exist_ok=False)
    environment = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                       WANDB_MODE="disabled", OMP_NUM_THREADS="4",
                       MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    worker = Path(__file__).with_name("_stream.py").resolve()
    for i, (shape, seed, method) in enumerate(selected, 1):
        folder = output / stream_id(shape, seed, method)
        print(f"[{i}/{len(selected)}] {folder.name}", flush=True)
        subprocess.run([sys.executable, str(worker), str(assets), str(folder),
                        shape, str(seed), method], env=environment, check=True)
    write_counts(output, selected)
    print(f"Counts saved in {output / 'streams.csv'}")


if __name__ == "__main__":
    main()
