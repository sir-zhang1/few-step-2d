"""Exact finite-sample metrics. All distances are in standardized data space."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist, pdist

from .core import EDGE, MOON_SD, NOISE

BANDWIDTHS = (2., 1., 0.5, 0.25, 0.125)
DIRECTIONS = 64
BLOCK = 512


def kernel_sums(d2: np.ndarray) -> np.ndarray:
    """Sum exp(-||x-y||² / (2*h²)) for five dyadic h. Overwrites scratch space."""
    d2 *= -1. / (2 * BANDWIDTHS[0]**2)
    np.exp(d2, out=d2)
    out = np.empty(len(BANDWIDTHS))
    out[0] = d2.sum()
    for i in range(1, len(out)):
        # Halving h raises the preceding kernel to the fourth power.
        np.square(d2, out=d2)
        np.square(d2, out=d2)
        out[i] = d2.sum()
    return out


def gram_mean(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """Blockwise mean over all ordered pairs, including the diagonal for x=x."""
    out = np.zeros(len(BANDWIDTHS))
    for i in range(0, len(x), BLOCK):
        a = x[i:i + BLOCK]
        if y is None:
            out += len(a) + 2 * kernel_sums(pdist(a, metric="sqeuclidean"))
            for j in range(0, i, BLOCK):
                out += 2 * kernel_sums(cdist(a, x[j:j + BLOCK], metric="sqeuclidean"))
        else:
            for j in range(0, len(y), BLOCK):
                out += kernel_sums(cdist(a, y[j:j + BLOCK], metric="sqeuclidean"))
    return out / (len(x) * (len(x) if y is None else len(y)))


def leakage(kind: str, x: np.ndarray) -> float:
    """Off-support mass (checker) or distance to either noiseless arc > 2 sigma."""
    if kind == "checker":
        cells = np.floor((x / EDGE + 1) * 2).astype(np.int64)
        inside = ((cells >= 0) & (cells < 4)).all(axis=1)
        return float(np.mean(~inside | (cells.sum(axis=1) % 2 != 0)))
    if kind != "moons":
        raise ValueError(kind)
    centered = x * np.array(MOON_SD)
    distances = []
    for sign in (1, -1):
        a, b = (centered * sign + [0.5, 0.25]).T
        # For b<0 the closest point of the upper semicircle is an endpoint.
        distances.append(np.where(b >= 0, np.abs(np.hypot(a, b) - 1),
                                  np.hypot(np.abs(a) - 1, b)))
    return float(np.mean(np.minimum(*distances) > 2 * NOISE))


def projections(x: np.ndarray) -> np.ndarray:
    angles = np.arange(DIRECTIONS) * (math.pi / DIRECTIONS)
    # Only two coordinates. Use direct arithmetic rather than a threaded BLAS GEMM.
    projected = np.cos(angles)[:, None] * x[:, 0] + np.sin(angles)[:, None] * x[:, 1]
    return np.sort(projected, axis=1)


class Metrics:
    def __init__(self, kind: str, ref: np.ndarray):
        self.kind = kind
        self.ref = np.asarray(ref, dtype=np.float64)
        self.yy = gram_mean(self.ref)
        self.proj = projections(self.ref)

    def __call__(self, x: np.ndarray) -> dict[str, float]:
        x = np.asarray(x, dtype=np.float64)
        if (x.shape != self.ref.shape or x.ndim != 2 or x.shape[1] != 2
                or not np.isfinite(x).all() or len(x) < 2):
            raise ValueError("Expected equal-size finite 2D samples, n>=2.")
        n = len(x)
        xx, xy = gram_mean(x), gram_mean(x, self.ref)
        biased = xx + self.yy - 2 * xy
        unbiased = ((xx + self.yy) * n - 2) / (n - 1) - 2 * xy
        values = {
            "mmd2": float(biased.mean()),
            "mmd2_unbiased": float(unbiased.mean()),
            "sw1": float(np.abs(projections(x) - self.proj).mean()),
            "rms": float(np.sqrt(np.mean(x**2))),
            "leak": leakage(self.kind, x),
        }
        for h, m in zip(BANDWIDTHS, biased):
            values[f"mmd2_h{h:g}"] = float(m)
        return values
