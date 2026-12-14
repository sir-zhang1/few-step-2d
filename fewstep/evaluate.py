"""Evaluate stored EMA weights. No optimization or model selection on test data."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from .core import DATASETS, MODELS, NFES, SEEDS, cpu_setup, data, generator, read_model
from .metrics import Metrics
from .samplers import A0, MAIN, Sampler, sample

EVAL_SIZE = 4096
STARTS = (0.005, 0.01, 0.05, 0.10, 0.20)


def holdout(kind: str, seed: int, n: int):
    # A stream per purpose. The same latents and references are reused within a pair.
    z = torch.randn(n, 2, generator=generator(40000 + seed))
    ref = data(kind, n, generator(50000 + seed))
    real = data(kind, n, generator(60000 + seed))
    return z, ref, real


def evaluate(root: Path, kind: str, seed: int, n: int, nfes: list[int],
             sensitivity: bool) -> list[dict]:
    nets = {m: read_model(root / "weights" / f"{kind}_{m}_{seed}.pt") for m in MODELS}
    z, ref, real = holdout(kind, seed, n)
    score = Metrics(kind, ref.numpy())
    base = dict(data=kind, seed=seed, n=n)
    rows = [dict(**base, sampler="real", nfe=0, a0=0., **score(real.numpy()))]
    for k in nfes:
        specs = [s for s in MAIN if s.accepts(k)]
        if sensitivity and k in (4, 8, 16):
            specs += [Sampler("start", "eps", "angle", a0=a) for a in STARTS if a != A0]
        for spec in specs:
            output = sample(nets[spec.model], z, spec, k)
            rows.append(dict(**base, sampler=spec.name, nfe=k, a0=spec.a0,
                             **score(output.numpy())))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("run"))
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--nfes", nargs="+", type=int, default=NFES)
    p.add_argument("--n", type=int, default=EVAL_SIZE)
    p.add_argument("--no-sensitivity", action="store_true")
    args = p.parse_args()
    cpu_setup()
    dest = args.root / "metrics.csv"
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        w = None
        for seed in args.seeds:
            for kind in args.datasets:
                rows = evaluate(args.root, kind, seed, args.n, args.nfes,
                                not args.no_sensitivity)
                if w is None:
                    w = csv.DictWriter(f, fieldnames=rows[0].keys())
                    w.writeheader()
                w.writerows(rows)
                f.flush()
                print(f"{kind} seed {seed}: {len(rows)} rows", flush=True)
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    main()
