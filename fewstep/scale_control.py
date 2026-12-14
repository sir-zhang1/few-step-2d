"""Compare trajectories after independently rescaling each final batch to unit RMS.

This is a post-hoc diagnostic, not a new sampler. It uses the known target second
moment, no reference points for fitting, and the exact paired evaluation batches.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import statistics as stats

import numpy as np
from scipy.stats import t

from .core import DATASETS, SEEDS, cpu_setup, read_model
from .evaluate import EVAL_SIZE, holdout
from .metrics import Metrics
from .samplers import DDIM, DDIM_STEP, FM, FM_STEP, sample
from .summarize import group, mean_sd, read_csv, write_csv

BUDGETS = (4, 8)
METHODS = (DDIM, DDIM_STEP, FM, FM_STEP)
KEYS = ("mmd2", "mmd2_unbiased", "sw1", "rms", "leak")


def unit_rms(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Return x / sqrt(mean(x**2)) using a single factor for all n*d coordinates."""
    x = np.asarray(points, dtype=np.float64)
    if x.ndim != 2 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite matrix")
    r = float(np.sqrt(np.mean(np.square(x))))
    if not 0 < r < math.inf:
        raise ValueError("Undefined scale for a zero or nonfinite batch")
    return x / r, r


def measure(root: Path) -> list[dict]:
    source = {(r["data"], r["seed"], r["nfe"], r["sampler"]): r
              for r in read_csv(root / "metrics.csv") if r["sampler"] != "start"}
    rows = []
    for data in DATASETS:
        for seed in SEEDS:
            z, reference, _ = holdout(data, seed, EVAL_SIZE)
            metric = Metrics(data, reference.numpy())
            nets = {m: read_model(root / "weights" / f"{data}_{m}_{seed}.pt")
                    for m in ("eps", "fm")}
            for k in BUDGETS:
                for spec in METHODS:
                    x = sample(nets[spec.model], z, spec, k).numpy()
                    adjusted, scale = unit_rms(x)
                    initial = source[data, seed, k, spec.name]
                    if initial["n"] != len(x) or abs(scale - initial["rms"]) > 5e-5:
                        raise ValueError(f"Check the supplied results: {data}/{seed}/{spec.name}/{k}")
                    values = metric(adjusted)
                    if abs(values["rms"] - 1.) > 1e-12:
                        raise ArithmeticError("Post-normalization RMS is not 1")
                    rows.append(dict(data=data, seed=seed, n=len(x), nfe=k,
                                     sampler=spec.name, original_rms=scale, **values))
    return rows


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    summary, paired = [], []
    for (d, k, s), g in group(rows, ("data", "nfe", "sampler")).items():
        summary.append(dict(data=d, nfe=k, sampler=s, seeds=len(g),
                            **mean_sd(g, ("original_rms",) + KEYS)))
    for (d, k), g in group(rows, ("data", "nfe")).items():
        index = {(r["seed"], r["sampler"]): r for r in g}
        if len(index) != len(g) or len(index) != len(SEEDS) * len(METHODS):
            raise ValueError("Expected a full, unique paired grid")
        for right in ("ddim", "fm"):
            left = right + "_step"
            for key in ("mmd2", "sw1", "leak"):
                diffs = [index[i, left][key] - index[i, right][key] for i in SEEDS]
                mu, sd = stats.mean(diffs), stats.stdev(diffs)
                margin = float(t.ppf(.975, len(diffs) - 1)) * sd / math.sqrt(len(diffs))
                paired.append(dict(data=d, nfe=k, left=left, right=right, metric=key,
                                   seeds=len(diffs), mean_diff=mu, sd=sd, ci_low=mu-margin,
                                   ci_high=mu+margin, negative=sum(v < 0 for v in diffs)))
    return summary, paired


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--dest", type=Path, default=Path("rebuilt/scale"))
    args = parser.parse_args()
    if args.dest.exists() and any(args.dest.iterdir()):
        parser.error("Use an empty --dest directory to preserve existing outputs.")
    cpu_setup()
    rows = measure(args.root)
    summary, paired = summarize(rows)
    args.dest.mkdir(parents=True, exist_ok=True)
    for name, table in (("scale", rows), ("scale_summary", summary), ("scale_paired", paired)):
        write_csv(args.dest / (name + ".csv"), table)
    print(f"{len(rows)} unit-RMS batches, {len(summary)} settings and {len(paired)} paired contrasts.")
    print(f"Saved to {args.dest}")


if __name__ == "__main__":
    main()
