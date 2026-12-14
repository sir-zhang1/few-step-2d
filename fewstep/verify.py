"""Validate the full experiment and replay selected raw metrics from the weights."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics as st
from collections import Counter
from pathlib import Path

import torch

from .core import DATASETS, MODELS, NFES, SEEDS, TrainConfig, cpu_setup, read_model
from .evaluate import EVAL_SIZE, STARTS, holdout
from .metrics import Metrics
from .samplers import DDIM, FM, FM_STEP, MAIN, MID, TIMED, sample
from .summarize import group, read_csv


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(a, b, label, tol=1e-11):
    require(math.isclose(a, b, abs_tol=tol, rel_tol=tol), f"{label}: {a} != {b}")


def validate_logs(root):
    cfg = TrainConfig()
    for kind, seed in itertools.product(DATASETS, SEEDS):
        records = []
        for model in MODELS:
            stem = f"{kind}_{model}_{seed}"
            meta = json.loads((root / "logs" / (stem + ".json")).read_text())
            with (root / "logs" / (stem + ".csv")).open(newline="") as f:
                steps = list(csv.DictReader(f))
            require([int(r["step"]) for r in steps] ==
                    list(range(cfg.log_every, cfg.steps + 1, cfg.log_every)), stem)
            require(all(math.isfinite(float(r["mean_train_loss"])) for r in steps), stem)
            checkpoint = root / "weights" / (stem + ".pt")
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            for obj in (saved, meta):
                require((obj["data"], obj["method"], obj["seed"], obj["config"]) ==
                        (kind, model, seed, cfg.serialize()), stem + ": wrong configuration")
            net = read_model(checkpoint)
            require(sum(p.numel() for p in net.parameters()) == meta["parameters"] == 36866,
                    stem + ": size mismatch")
            require(all(torch.isfinite(p).all() for p in net.parameters()), stem + ": non-finite")
            records.append(meta)
        for key in ("config", "init_sha256", "batches_sha256"):
            require(records[0][key] == records[1][key], f"{kind}/{seed}: not paired at {key}")
    print("32 CPU checkpoints and training histories, 16 matched pairs: OK")


def validate_tables(root):
    rows = read_csv(root / "metrics.csv")
    expected = [("real", 0, 0.)] + [(s.name, k, s.a0) for k in NFES
                                    for s in MAIN if s.accepts(k)]
    expected += [("start", k, start) for k in (4, 8, 16) for start in STARTS]
    lookup = {(r["data"], r["seed"], r["sampler"], r["nfe"], r["a0"]): r for r in rows}
    keys = {(d, i, *cfg) for d, i, cfg in itertools.product(DATASETS, SEEDS, expected)}
    require(len(rows) == len(lookup) and set(lookup) == keys, "Incomplete metric grid")
    for row in rows:
        require(row["n"] == EVAL_SIZE and 0 <= row["leak"] <= 1, "Invalid evaluation count/rate")
        require(row["mmd2"] >= -1e-12 and row["sw1"] >= 0 and row["rms"] >= 0, "Invalid metric")
        bands = [v for k, v in row.items() if k.startswith("mmd2_h")]
        require(len(bands) == 5, "Missing bandwidth")
        close(row["mmd2"], st.mean(bands), "multi-band MMD")

    timing = read_csv(root / "timing.csv")
    info = json.loads((root / "timing.json").read_text())
    require((info["device"], info["threads"], info["warmup"], info["repeats"], info["n"]) ==
            ("cpu", 1, 3, 11, EVAL_SIZE), "Wrong benchmark configuration")
    tkeys = {(d, i, s.name, k, rep) for d, i, s, k, rep in
             itertools.product(DATASETS, SEEDS, TIMED, NFES, range(info["repeats"])) if s.accepts(k)}
    actual = [(r["data"], r["seed"], r["sampler"], r["nfe"], r["repeat"]) for r in timing]
    require(Counter(actual) == Counter(tkeys), "Incomplete timer grid")
    require(all(r["ms"] > 0 and math.isfinite(r["ms"]) and r["n"] == EVAL_SIZE for r in timing),
            "Invalid times")
    medians = {k: st.median(r["ms"] for r in g)
               for k, g in group(timing, ("data", "seed", "sampler", "nfe")).items()}
    summary = read_csv(root / "summary.csv")
    groups = group(rows, ("data", "sampler", "nfe", "a0"))
    require(len(summary) == len(groups), "Missing summaries")
    for r in summary:
        d, s, k, a = (r[t] for t in ("data", "sampler", "nfe", "a0"))
        raw = groups.pop((d, s, k, a))
        require(len(raw) == r["seeds"] == len(SEEDS), "Incorrect number of seeds")
        for col in ("mmd2", "sw1", "rms", "leak", "mmd2_unbiased", "ms"):
            if col == "ms":
                if (d, SEEDS[0], s, k) not in medians:
                    require(r["ms_mean"] is None, "Time reported for an untimed variant")
                    continue
                values = [medians[d, seed, s, k] for seed in SEEDS]
            else:
                values = [v[col] for v in raw]
            close(r[col + "_mean"], st.mean(values), col)
            close(r[col + "_sd"], st.stdev(values), col)
    print(f"{len(rows)} metric rows and {len(timing)} timing observations: OK")

    diag = read_csv(root / "oracle.csv")
    methods = ("oracle", "ddim", "ddim_first", "fm_match", "fm_match_first")
    required = set(itertools.product(DATASETS, SEEDS, (4, 8, 16), methods))
    for r in diag:
        required.remove((r["data"], r["seed"], r["nfe"], r["sampler"]))
        require(r["matched_max"] < 1.e-8 and r["quadrature_max"] < 1.e-8,
                "Conditional-mean checks failed")
        if r["sampler"] in ("ddim", "fm_match"):
            m = lookup[r["data"], r["seed"], r["sampler"], r["nfe"], DDIM.a0]
            close(r["mmd2"], m["mmd2"], "diagnostic / main run agreement", 1e-8)
    require(not required, "Incomplete conditional-mean comparison")
    boundary = read_csv(root / "boundary.csv")
    require(len(boundary) == 40, "Missing large-sample checks")
    for r in boundary:
        require(r["n"] == 65536 and r["nfe"] == 8, "Wrong boundary configuration")
        close(r["outside"] + r["wrong"], r["leak"], "checker decomposition")
        close(r["became_invalid"] - r["became_valid"], r["delta"], "paired status")
    moments = read_csv(root / "moment.csv")
    require(len(moments) == 16, "Missing moment checks")
    for r in moments:
        require(r["n"] == 65536, "Wrong moment sample size")
        for prefix in ("base", "step"):
            close(r[prefix + "_formula"], r[prefix + "_measured"], "moment diagnostic", .025)
    print("Reference paths, quadrature, boundary decomposition and moment checks: OK")
    return lookup


def replay(root, lookup):
    # Re-creation on another CPU can differ in the last bits. Do not compare wall times.
    seed = SEEDS[0]
    for kind in DATASETS:
        z, ref, _ = holdout(kind, seed, EVAL_SIZE)
        metrics = Metrics(kind, ref.numpy())
        for spec in (DDIM, FM, FM_STEP, MID):
            net = read_model(root / "weights" / f"{kind}_{spec.model}_{seed}.pt")
            values = metrics(sample(net, z, spec, 8).numpy())
            target = lookup[kind, seed, spec.name, 8, spec.a0]
            for col in ("mmd2", "sw1", "rms", "leak"):
                close(target[col], values[col], f"replay {kind} {spec.name} {col}",
                      2. / EVAL_SIZE if col == "leak" else 5e-5)
    print("Replayed eight NFE=8 results from saved weights: OK")


def validate_hashes(root):
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        return
    lines = manifest.read_text().splitlines()
    for line in lines:
        digest, filename = line.split("  ", maxsplit=1)
        path = (root / filename).resolve()
        require(path.is_relative_to(root.resolve()), "Invalid path in manifest")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                "Checksum failed: " + filename)
    print(f"All {len(lines)} recorded artifacts match SHA-256.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results"))
    p.add_argument("--skip-replay", action="store_true")
    args = p.parse_args()
    cpu_setup()
    validate_hashes(args.root)
    validate_logs(args.root)
    lookup = validate_tables(args.root)
    if not args.skip_replay:
        replay(args.root, lookup)


if __name__ == "__main__":
    main()
