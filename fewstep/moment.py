"""One-step second-moment identity under an actual marginal (no learned weights)."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from .core import DATASETS, SEEDS, cpu_setup, data, generator
from .oracle import ConditionalMean
from .summarize import group, mean_sd, write_csv


def check(kind: str, seed: int, n: int):
    # Unit variance in each data coordinate. Use fresh draws, not the generated chain.
    x = data(kind, n, generator(90000 + seed)).double()
    z = torch.randn(n, 2, generator=generator(100000 + seed), dtype=torch.float64)
    theta, delta = math.pi / 4, math.pi / 8
    a, b = math.sin(theta), math.cos(theta)
    u, v = a * x + b * z, b * x - a * z
    t = torch.full((n, 1), .5, dtype=torch.float64)
    eps = ConditionalMean(kind, "eps")(u, t)
    fitted = (b * u - eps) / a
    co, si = math.cos(delta), math.sin(delta)
    baseline = co * u + si * fitted
    adjusted = baseline + (1 - co) * u
    # Use independent algebraic expressions for theoretical and observed values.
    unexplained = float((v - fitted).square().mean())
    predictable = float(fitted.square().mean())
    return dict(data=kind, seed=seed, n=n, theta=theta, delta=delta,
                predictive_power=predictable, residual_power=unexplained,
                target=float((co * u + si * v).square().mean()),
                base_formula=1 - si**2 * unexplained, base_measured=float(baseline.square().mean()),
                step_formula=1 + si**2 * predictable, step_measured=float(adjusted.square().mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("run"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--n", type=int, default=65536)
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    cpu_setup()
    rows = [check(d, s, args.n) for d in DATASETS for s in args.seeds]
    write_csv(args.root / "moment.csv", rows)
    keys = tuple(rows[0])[5:]
    summary = [dict(data=d, seeds=len(rs), **mean_sd(rs, keys))
               for (d,), rs in group(rows, ("data",)).items()]
    write_csv(args.root / "moment_summary.csv", summary)
    print("Finished one-step variance checks.")


if __name__ == "__main__":
    main()
