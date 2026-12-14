"""Data distributions, time-conditioned MLP and paired training objectives."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

DATASETS = ("moons", "checker")
MODELS = ("eps", "fm")
SEEDS = (11, 23, 37, 47, 59, 71, 83, 97)
NFES = (1, 2, 4, 8, 16, 32, 64)
NOISE = 0.06
# Population mean and standard deviations before standardizing the moons.
MOON_SD = (math.sqrt(0.75 + NOISE**2),
           math.sqrt(0.5 + 0.25**2 - 1 / math.pi + NOISE**2))
EDGE = math.sqrt(3.0)


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 16_000
    batch: int = 512
    width: int = 128
    lr: float = 0.002
    ema: float = 0.999
    log_every: int = 200

    def serialize(self) -> dict:
        return asdict(self)


def cpu_setup() -> None:
    """Call once in a fresh process, before creating tensors."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(seed)


def data(kind: str, n: int, g: torch.Generator) -> Tensor:
    """Independent draws with known population moments, no fitted preprocessing."""
    if kind == "moons":
        phi = math.pi * torch.rand(n, generator=g)
        sign = 1.0 - 2.0 * torch.randint(2, (n,), generator=g)
        # Center the two arcs (cos(phi), sin(phi)) and (1-cos(phi), .5-sin(phi)).
        xy = torch.stack((phi.cos() - 0.5, phi.sin() - 0.25), dim=1)
        xy = sign[:, None] * xy + NOISE * torch.randn(n, 2, generator=g)
        return xy / xy.new_tensor(MOON_SD)
    if kind == "checker":
        # One of eight alternating cells on a 4 by 4 board.
        i = torch.randint(4, (n,), generator=g)
        j = 2 * torch.randint(2, (n,), generator=g) + (i % 2)
        u = torch.rand(n, 2, generator=g)
        return (torch.stack((i, j), dim=1) + u - 2) * (EDGE / 2)
    raise ValueError(kind)


class MLP(nn.Module):
    """Two spatial coordinates plus time, each with four Fourier frequencies."""
    def __init__(self, width: int = 128):
        super().__init__()
        self.register_buffer("freq", torch.tensor([1., 2., 4., 8.]))
        self.layers = nn.Sequential(
            nn.Linear(27, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, 2),
        )

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        # t is B x 1. Both networks see the very same input feature map.
        xt = torch.cat((x, t), dim=1)
        phase = torch.cat((x, math.pi * t), dim=1).unsqueeze(2) * self.freq
        phase = phase.flatten(1)
        return self.layers(torch.cat((xt, phase.sin(), phase.cos()), dim=1))


def training_pair(model: str, x: Tensor, z: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """Time runs from noise to data for both objectives."""
    if model == "eps":
        theta = (math.pi / 2) * t
        return theta.sin() * x + theta.cos() * z, z
    if model == "fm":
        return torch.lerp(z, x, t), x - z
    raise ValueError(model)


def read_model(path) -> MLP:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = MLP(saved["config"]["width"])
    model.load_state_dict(saved["ema"])
    return model.eval()
