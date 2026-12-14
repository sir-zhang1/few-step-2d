"""Train each baseline with identical random streams and a fixed final EMA."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .core import (DATASETS, MODELS, SEEDS, MLP, TrainConfig, cpu_setup, data,
                   generator, training_pair)


def lr_at(i: int, c: TrainConfig) -> float:
    warm = max(1, c.steps // 50)
    if i <= warm:
        return c.lr * i / warm
    p = (i - warm) / (c.steps - warm)
    return c.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))


def train(kind: str, method: str, seed: int, cfg: TrainConfig, root: Path) -> None:
    stem = f"{kind}_{method}_{seed}"
    out, logs = root / "weights", root / "logs"
    out.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    metadata = dict(data=kind, method=method, seed=seed, config=cfg.serialize())
    torch.manual_seed(seed)
    model = MLP(cfg.width)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    params, target_params = list(model.parameters()), list(ema.parameters())
    init_hash = hashlib.sha256(b"".join(
        p.detach().numpy().tobytes() for p in params)).hexdigest()
    # Reset these streams for the second model, independently of its forward pass.
    gx, gz, gt = [generator(seed + offset) for offset in (10000, 20000, 30000)]
    sentinels = hashlib.sha256()
    rows = []
    t0 = time.perf_counter()
    total = 0.
    for i in range(1, cfg.steps + 1):
        x = data(kind, cfg.batch, gx)
        z = torch.randn(cfg.batch, 2, generator=gz)
        t = torch.rand(cfg.batch, 1, generator=gt)
        if i in (1, cfg.steps // 2, cfg.steps):
            for tensor in (x, z, t):
                sentinels.update(tensor.numpy().tobytes())
        inp, truth = training_pair(method, x, z, t)
        lr = lr_at(i, cfg)
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(inp, t), truth)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for avg, param in zip(target_params, params):
                avg.lerp_(param, 1.0 - cfg.ema)
        total += float(loss.detach())
        if i % cfg.log_every == 0 or i == cfg.steps:
            mean_loss = total / ((i - 1) % cfg.log_every + 1)
            if not math.isfinite(mean_loss):
                raise FloatingPointError(f"{stem} diverged at {i}")
            rows.append((i, lr, mean_loss, time.perf_counter() - t0))
            total = 0.
    seconds = time.perf_counter() - t0
    with (logs / f"{stem}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "lr", "mean_train_loss", "elapsed_s"])
        w.writerows(rows)
    info = dict(**metadata, parameters=sum(p.numel() for p in params),
                seconds=seconds, init_sha256=init_hash, batches_sha256=sentinels.hexdigest(),
                torch=str(torch.__version__), python=platform.python_version(),
                machine=platform.machine(), system=platform.system(), threads=torch.get_num_threads())
    (logs / f"{stem}.json").write_text(json.dumps(info, indent=2) + "\n")
    tmp = out / f"{stem}.tmp"
    torch.save(dict(**metadata, ema=ema.state_dict()), tmp)
    tmp.replace(out / f"{stem}.pt")
    print(f"{stem}: {seconds:.2f} s | loss {rows[-1][2]:.5f}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("run"))
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--steps", type=int, default=TrainConfig.steps)
    p.add_argument("--resume", action="store_true", help="Skip finished jobs with matching settings.")
    args = p.parse_args()
    if args.steps < 1:
        p.error("--steps must be positive")
    cpu_setup()
    cfg = TrainConfig(steps=args.steps)
    for idx, seed in enumerate(args.seeds):
        for kind in args.datasets:
            for method in MODELS[::(-1 if idx % 2 else 1)]:
                weight = args.root / "weights" / f"{kind}_{method}_{seed}.pt"
                if args.resume and weight.exists():
                    obj = torch.load(weight, map_location="cpu", weights_only=True)
                    if (obj["config"], obj["data"], obj["method"], obj["seed"]) != (
                            cfg.serialize(), kind, method, seed):
                        raise ValueError(f"Configuration mismatch: {weight}")
                    continue
                train(kind, method, seed, cfg, args.root)


if __name__ == "__main__":
    main()
