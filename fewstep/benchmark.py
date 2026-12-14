"""Single-thread CPU wall clock. Keep warmups and all measured batch latencies separate."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import torch

from .core import DATASETS, MODELS, NFES, SEEDS, cpu_setup, generator, read_model
from .evaluate import EVAL_SIZE
from .samplers import TIMED, sample


def processor() -> str:
    if platform.system() == "Darwin":
        q = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                           capture_output=True, text=True, check=False)
        if q.returncode == 0:
            return q.stdout.strip()
    return platform.processor() or platform.machine()


def benchmark(root: Path, kind: str, seed: int, n: int, nfes: list[int],
              repeats: int, warmup: int) -> list[tuple]:
    nets = {m: read_model(root / "weights" / f"{kind}_{m}_{seed}.pt") for m in MODELS}
    z = torch.randn(n, 2, generator=generator(40000 + seed))
    rng = random.Random(70000 + seed + 1000 * DATASETS.index(kind))
    tasks = [(s, k) for s in TIMED for k in nfes if s.accepts(k)]
    rows = []
    for rep in range(-warmup, repeats):
        rng.shuffle(tasks)
        for order, (spec, k) in enumerate(tasks):
            net = nets[spec.model]
            start = time.perf_counter_ns()
            y = sample(net, z, spec, k)
            elapsed = time.perf_counter_ns() - start
            if not torch.isfinite(y).all():
                raise FloatingPointError(spec.name)
            if rep >= 0:
                rows.append((kind, seed, n, spec.name, k, rep, order, elapsed / 1e6))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("run"))
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--nfes", nargs="+", type=int, default=NFES)
    p.add_argument("--n", type=int, default=EVAL_SIZE)
    p.add_argument("--repeats", type=int, default=11)
    p.add_argument("--warmup", type=int, default=3)
    args = p.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        p.error("Invalid number of warmups or repeats.")
    cpu_setup()
    info = dict(device="cpu", processor=processor(), system=platform.system(),
                machine=platform.machine(), python=platform.python_version(),
                torch=str(torch.__version__), threads=torch.get_num_threads(),
                dtype=str(torch.get_default_dtype()), warmup=args.warmup,
                repeats=args.repeats, n=args.n, timed="sample() only, with grid construction")
    dest = args.root / "timing.csv"
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["data", "seed", "n", "sampler", "nfe", "repeat", "order", "ms"])
        for seed in args.seeds:
            for kind in args.datasets:
                rows = benchmark(args.root, kind, seed, args.n, args.nfes,
                                 args.repeats, args.warmup)
                w.writerows(rows)
                f.flush()
                print(f"timed {kind} {seed}, {len(rows)} measurements", flush=True)
    dest.with_suffix(".tmp").replace(dest)
    dest.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
