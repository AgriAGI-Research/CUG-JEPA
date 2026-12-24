"""Internal worker. The public launcher sets thread limits before imports."""
import sys
from pathlib import Path

from evaluate import jobs, run_stream, verify_assets


if __name__ == "__main__":
    assets, directory, shape, seed, method = sys.argv[1:]
    if (shape, int(seed), method) not in jobs():
        raise ValueError("Unknown stream")
    verify_assets(Path(assets), {shape})
    run_stream(Path(assets), Path(directory), shape, int(seed), method)
