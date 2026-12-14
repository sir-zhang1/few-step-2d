"""Summarize seed-level data. Repeats of the timer are NOT independent models."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

from scipy.stats import t as student

METRICS = ("mmd2", "mmd2_unbiased", "sw1", "rms", "leak")
PAIRS = (("ddim", "fm"), ("ddim_step", "ddim"), ("fm_step", "fm"),
         ("ddim_end", "ddim"), ("fm_end", "fm"), ("fm_mid", "fm"),
         ("fm_angle", "fm"), ("fm_match", "fm_angle"), ("ddim", "fm_match"),
         ("fm_step", "fm_mid"), ("ddim_step", "fm_step"))


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return [{k: v if k in ("data", "sampler", "method", "left", "right", "metric")
                 else float(v) if v else None for k, v in row.items()}
                for row in csv.DictReader(f)]


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group(rows: list[dict], keys: tuple) -> dict:
    g = defaultdict(list)
    for row in rows:
        g[tuple(row[k] for k in keys)].append(row)
    return g


def mean_sd(rows: list[dict], names: tuple) -> dict:
    stats = {}
    for name in names:
        values = [r[name] for r in rows]
        stats[name + "_mean"] = st.mean(values)
        stats[name + "_sd"] = st.stdev(values) if len(values) > 1 else None
    return stats


def summarize(root: Path) -> None:
    raw = read_csv(root / "metrics.csv")
    timing = read_csv(root / "timing.csv")
    oracle = read_csv(root / "oracle.csv")
    # Median over repeat runs, then a mean and sample SD over trained seeds.
    latencies = {key: st.median(r["ms"] for r in rows)
                 for key, rows in group(timing, ("data", "seed", "sampler", "nfe")).items()}
    metrics = METRICS + tuple(k for k in raw[0] if k.startswith("mmd2_h"))
    summary = []
    for (d, s, k, a), rows in group(raw, ("data", "sampler", "nfe", "a0")).items():
        ms = [latencies.get((d, r["seed"], s, k)) for r in rows]
        if any(v is None for v in ms) and not all(v is None for v in ms):
            raise ValueError(f"Incomplete timing coverage: {d}, {s}, {k}")
        summary.append(dict(data=d, sampler=s, nfe=int(k), a0=a, seeds=len(rows),
                            **mean_sd(rows, metrics),
                            ms_mean=st.mean(ms) if None not in ms else None,
                            ms_sd=st.stdev(ms) if None not in ms and len(ms) > 1 else None))
    write_csv(root / "summary.csv", summary)

    oracle_stats = []
    for (d, s, k), rows in group(oracle, ("data", "sampler", "nfe")).items():
        oracle_stats.append(dict(data=d, sampler=s, nfe=int(k), seeds=len(rows),
                                 **mean_sd(rows, METRICS + ("endpoint_rmse",)),
                                 matched_max=max(r["matched_max"] for r in rows),
                                 quadrature_max=max(r["quadrature_max"] for r in rows)))
    write_csv(root / "oracle_summary.csv", oracle_stats)

    pairs = []
    for (d, k), rows in group(raw, ("data", "nfe")).items():
        lookup = {(r["sampler"], r["seed"]): r for r in rows if r["sampler"] != "start"}
        seeds = sorted({r["seed"] for r in rows})
        if len(seeds) < 2:
            continue
        q = float(student.ppf(.975, len(seeds) - 1)) / math.sqrt(len(seeds))
        for left, right in PAIRS:
            if not all((s, seed) in lookup for s in [left, right] for seed in seeds):
                continue
            for metric in METRICS:
                delta = [lookup[left, j][metric] - lookup[right, j][metric] for j in seeds]
                mu, sd = st.mean(delta), st.stdev(delta)
                pairs.append(dict(data=d, nfe=int(k), left=left, right=right, metric=metric,
                                  seeds=len(seeds), mean_diff=mu, sd=sd, ci_low=mu-q*sd,
                                  ci_high=mu+q*sd, negative=sum(v < 0 for v in delta)))
    write_csv(root / "paired.csv", pairs)

    log = [json.loads(f.read_text()) for f in sorted((root / "logs").glob("*.json"))]
    jobs = []
    for (d, m), rows in group(log, ("data", "method")).items():
        jobs.append(dict(data=d, method=m, seeds=len(rows), **mean_sd(rows, ("seconds",))))
    write_csv(root / "training_summary.csv", jobs)
    print(f"{len(summary)} settings, {len(pairs)} paired contrasts, "
          f"{len(oracle_stats)} diagnostic settings, {len(jobs)} training groups.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("run"))
    args = p.parse_args()
    summarize(args.root)


if __name__ == "__main__":
    main()
