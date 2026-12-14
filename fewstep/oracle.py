"""Diagnostic conditional means for the two known 2D densities.

These functions use the population distribution. Never used in training, the
ordinary samplers, or the latency benchmark. 'first' substitutes exactly one
prediction and is a counterfactual, not an equal-cost competitor.
"""
from __future__ import annotations

import argparse
import csv
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

from .core import (DATASETS, EDGE, MOON_SD, NOISE, SEEDS, cpu_setup, read_model)
from .evaluate import EVAL_SIZE, holdout
from .metrics import Metrics
from .samplers import DDIM, FM_MATCH, HALF_PI, sample


def checker_noise(u: np.ndarray, a: float, b: float) -> np.ndarray:
    """E[Z | a X + b Z = u], integrating exactly over the eight rectangles."""
    edge = np.linspace(-EDGE, EDGE, 5)
    grid = (u[:, :, None] - a * edge) / b
    lo, hi = grid[:, :, 1:], grid[:, :, :-1]
    # Use lower tails on the same side to avoid subtracting two values near 1.
    prob = np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
    first = (np.exp(-0.5 * lo**2) - np.exp(-0.5 * hi**2)) / math.sqrt(2 * math.pi)
    # A valid cell has matching parity in the two coordinates.
    mass = np.zeros(len(u))
    num = np.zeros_like(u)
    for parity in (0, 1):
        p = prob[:, :, parity::2].sum(axis=2)
        q = first[:, :, parity::2].sum(axis=2)
        mass += p[:, 0] * p[:, 1]
        num += q * p[:, ::-1]
    if np.any(mass == 0):
        raise FloatingPointError("Checker posterior underflow in a far tail.")
    return num / mass[:, None]


@lru_cache(maxsize=8)
def arc_quadrature(n: int):
    angles, w = np.polynomial.legendre.leggauss(n)
    phi = (angles + 1) * math.pi / 2
    mu = np.stack((np.cos(phi) - .5, np.sin(phi) - .25), axis=1) / MOON_SD
    return np.concatenate((mu, -mu)), np.tile(w, 2) / 4


def moon_noise(u: np.ndarray, a: float, b: float, order: int) -> np.ndarray:
    """Integrate the two noisy arcs with Gauss-Legendre quadrature."""
    centers, weights = arc_quadrature(order)
    var = b**2 + (a * NOISE / np.array(MOON_SD))**2
    out = np.empty_like(u)
    for i in range(0, len(u), 512):
        obs = u[i:i + 512]
        dx = obs[:, 0, None] - a * centers[:, 0]
        dy = obs[:, 1, None] - a * centers[:, 1]
        logp = -0.5 * (dx**2 / var[0] + dy**2 / var[1])
        p = np.exp(logp - logp.max(axis=1, keepdims=True)) * weights
        p /= p.sum(axis=1, keepdims=True)
        out[i:i + len(obs), 0] = (p * dx).sum(axis=1) * (b / var[0])
        out[i:i + len(obs), 1] = (p * dy).sum(axis=1) * (b / var[1])
    return out


class ConditionalMean:
    """The Bayes predictor for one batch at a common noise level."""
    def __init__(self, kind: str, model: str, order: int = 96):
        self.kind, self.model, self.order = kind, model, order

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r = float(t[0, 0])
        if self.model == "eps":
            a, b = math.sin(HALF_PI * r), math.cos(HALF_PI * r)
        elif self.model == "fm":
            a, b = r, 1 - r
        else:
            raise ValueError(self.model)
        if a == 0.:
            return -x if self.model == "fm" else x
        if b <= 0 or r >= 1:
            raise ValueError("Conditional mean evaluated at the data endpoint.")
        obs = x.detach().double().numpy()
        if self.kind == "moons":
            eps = moon_noise(obs, a, b, self.order)
        elif self.kind == "checker":
            eps = checker_noise(obs, a, b)
        else:
            raise ValueError(self.kind)
        ans = eps if self.model == "eps" else (obs - eps) / a
        return torch.from_numpy(ans).to(x.dtype)


class FirstOnly:
    def __init__(self, oracle, net):
        self.oracle, self.net, self.calls = oracle, net, 0

    def __call__(self, x, t):
        self.calls += 1
        return (self.oracle if self.calls == 1 else self.net)(x, t)


def diagnostics(root: Path, kind: str, seed: int, n: int, nfes: list[int]):
    z, ref, _ = holdout(kind, seed, n)
    score = Metrics(kind, ref.numpy())
    rows = []
    for k in nfes:
        truth = sample(ConditionalMean(kind, "eps"), z.double(), DDIM, k)
        other = sample(ConditionalMean(kind, "fm"), z.double(), FM_MATCH, k)
        agreement = float((truth - other).abs().max())
        quadrature = 0.
        if kind == "moons":
            finer = sample(ConditionalMean(kind, "eps", 192), z.double(), DDIM, k)
            quadrature = float((truth - finer).abs().max())
        base = dict(data=kind, seed=seed, n=n, nfe=k, matched_max=agreement,
                    quadrature_max=quadrature)
        rows.append(dict(**base, sampler="oracle", endpoint_rmse=0., **score(truth.numpy())))
        for spec in (DDIM, FM_MATCH):
            model = read_model(root / "weights" / f"{kind}_{spec.model}_{seed}.pt")
            patched = FirstOnly(ConditionalMean(kind, spec.model), model)
            for estimator, suffix in ((model, ""), (patched, "_first")):
                y = sample(estimator, z, spec, k)
                rmse = float((truth - y).square().mean().sqrt())
                rows.append(dict(**base, sampler=spec.name + suffix, endpoint_rmse=rmse,
                                 **score(y.numpy())))
            if patched.calls != k:
                raise AssertionError("First-step replacement changed step count")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("run"))
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--nfes", nargs="+", type=int, default=[4, 8, 16])
    p.add_argument("--n", type=int, default=EVAL_SIZE)
    args = p.parse_args()
    cpu_setup()
    dest = args.root / "oracle.csv"
    with dest.with_suffix(".tmp").open("w", newline="") as f:
        w = None
        for seed in args.seeds:
            for kind in args.datasets:
                rows = diagnostics(args.root, kind, seed, args.n, args.nfes)
                if w is None:
                    w = csv.DictWriter(f, fieldnames=rows[0].keys())
                    w.writeheader()
                w.writerows(rows)
                f.flush()
                print(f"conditional means: {kind}, {seed}", flush=True)
    dest.with_suffix(".tmp").replace(dest)


if __name__ == "__main__":
    main()
