"""Deterministic samplers. Every 'nfe' denotes the true number of MLP calls."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

A0 = 0.02
HALF_PI = math.pi / 2.0


def radius(r: float) -> float:
    return math.hypot(r, 1 - r)


def angle(r: float) -> float:
    return math.atan2(r, 1 - r)


def linear_time(theta: float) -> float:
    return math.sin(theta) / (math.sin(theta) + math.cos(theta))


@dataclass(frozen=True)
class Sampler:
    name: str
    model: str
    grid: str
    correction: str = "none"
    a0: float = 0.
    midpoint: bool = False

    def __post_init__(self):
        if self.model not in ("eps", "fm") or self.grid not in ("angle", "linear"):
            raise ValueError("Unknown model or grid.")
        if self.correction not in ("none", "step", "end") or not 0 <= self.a0 < 1:
            raise ValueError("Invalid correction or initial signal.")
        if self.model == "eps" and self.a0 == 0:
            raise ValueError("epsilon prediction requires a nonzero starting signal.")
        if self.midpoint and (self.model != "fm" or self.correction != "none"):
            raise ValueError("Midpoint is evaluated only for uncorrected FM.")

    def accepts(self, nfe: int) -> bool:
        return (nfe >= 1 and not (self.midpoint and nfe % 2)
                and not (self.correction == "end" and nfe == 1))

    def nodes(self, nfe: int) -> list[tuple[float, float]]:
        """Return (VP angle, interpolation fraction) pairs, including endpoints."""
        if not self.accepts(nfe):
            raise ValueError(f"Invalid NFE={nfe} for {self.name}")
        k = nfe // 2 if self.midpoint else nfe
        theta0 = math.asin(self.a0)
        r0 = linear_time(theta0)
        nodes = []
        for i in range(k):
            if self.grid == "angle":
                th = theta0 + (HALF_PI - theta0) * (i / k)
                nodes.append((th, linear_time(th)))
            else:
                r = r0 + (1 - r0) * (i / k)
                nodes.append((angle(r), r))
        return nodes + [(HALF_PI, 1.0)]

    def contraction(self, nfe: int) -> float:
        """Gaussian marginal standard deviation ratio for the uncorrected first-order scheme."""
        if self.midpoint:
            raise ValueError("The first-order formula is not for midpoint.")
        nodes = self.nodes(nfe)
        return math.prod(math.cos(b[0] - a[0]) for a, b in zip(nodes, nodes[1:]))


DDIM = Sampler("ddim", "eps", "angle", a0=A0)
FM = Sampler("fm", "fm", "linear")
DDIM_STEP = Sampler("ddim_step", "eps", "angle", "step", A0)
FM_STEP = Sampler("fm_step", "fm", "linear", "step")
FM_ANGLE = Sampler("fm_angle", "fm", "angle")
FM_MATCH = Sampler("fm_match", "fm", "angle", a0=A0)
MID = Sampler("fm_mid", "fm", "linear", midpoint=True)
DDIM_END = Sampler("ddim_end", "eps", "angle", "end", A0)
FM_END = Sampler("fm_end", "fm", "linear", "end")
MAIN = (DDIM, FM, DDIM_STEP, FM_STEP, FM_ANGLE, FM_MATCH, MID, DDIM_END, FM_END)
TIMED = (DDIM, FM, DDIM_STEP, FM_STEP, MID)


@torch.inference_mode()
def sample(net: nn.Module, z: Tensor, spec: Sampler, nfe: int, *,
           trace: bool = False) -> Tensor:
    """Integrate from a given batch of standard normals. No clipping or new noise."""
    nodes = spec.nodes(nfe)
    x = z if spec.model == "eps" or spec.a0 == 0 else radius(nodes[0][1]) * z
    states = [x] if trace else []
    for (th, r), (next_th, s) in zip(nodes, nodes[1:]):
        gain = 1 - math.cos(next_th - th) if spec.correction == "step" else 0.
        if spec.model == "eps":
            t = x.new_full((len(x), 1), th / HALF_PI)
            eps = net(x, t)
            x0 = (x - math.cos(th) * eps) / math.sin(th)
            new = math.sin(next_th) * x0 + math.cos(next_th) * eps
        else:
            t = x.new_full((len(x), 1), r)
            v = net(x, t)
            h = s - r
            if spec.midpoint:
                v = net(x + 0.5 * h * v, x.new_full((len(x), 1), r + h / 2))
            new = x + h * v
            gain *= radius(s) / radius(r)
        x = new + gain * x if gain else new
        if trace:
            states.append(x)
    if spec.correction == "end":
        x = x / spec.contraction(nfe)
        if trace:
            states[-1] = x
    return torch.stack(states) if trace else x
