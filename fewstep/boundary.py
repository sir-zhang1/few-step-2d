"""Independent large-sample check of the checkerboard failure at NFE=8."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .core import EDGE, MODELS, SEEDS, cpu_setup, generator, read_model
from .samplers import DDIM, DDIM_STEP, FM, FM_STEP, MID, sample
from .summarize import group, mean_sd, write_csv


def violation_masks(x: np.ndarray):
    cells = np.floor((x / EDGE + 1.) * 2).astype(np.int64)
    outside = ((cells < 0) | (cells >= 4)).any(axis=1)
    wrong = (~outside) & (cells.sum(axis=1) % 2 == 1)
    return outside, wrong


def check(root, seed, n, batch):
    nets = {m: read_model(root / "weights" / f"checker_{m}_{seed}.pt") for m in MODELS}
    # Disjoint from original latents, references, timer and optimization.
    z = torch.randn(n, 2, generator=generator(seed + 80000))
    rows, base = [], {}
    for spec in (DDIM, FM, DDIM_STEP, FM_STEP, MID):
        y = torch.cat([sample(nets[spec.model], part, spec, 8) for part in z.split(batch)])
        outside, wrong = violation_masks(y.numpy().astype(np.float64))
        leak = outside | wrong
        if spec in (DDIM, FM):
            base[spec.model] = leak
        prev = base[spec.model]
        rows.append(dict(seed=seed, sampler=spec.name, n=n, nfe=8,
                         outside=outside.mean(), wrong=wrong.mean(), leak=leak.mean(),
                         became_invalid=(~prev & leak).mean(), became_valid=(prev & ~leak).mean(),
                         delta=leak.mean() - prev.mean()))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("run"))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--n", type=int, default=65536)
    p.add_argument("--batch", type=int, default=4096)
    args = p.parse_args()
    cpu_setup()
    rows = []
    for seed in args.seeds:
        rows.extend(check(args.root, seed, args.n, args.batch))
    write_csv(args.root / "boundary.csv", rows)
    metrics = ("outside", "wrong", "leak", "became_invalid", "became_valid", "delta")
    summary = [dict(sampler=s, seeds=len(rs), n_per_seed=args.n, **mean_sd(rs, metrics))
               for (s,), rs in group(rows, ("sampler",)).items()]
    write_csv(args.root / "boundary_summary.csv", summary)
    print(f"Scored {len(args.seeds)} fresh latent batches of {args.n} points per method.")


if __name__ == "__main__":
    main()
