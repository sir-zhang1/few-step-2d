"""Export LaTeX table bodies. Works without LaTeX and without retraining."""
from __future__ import annotations

import argparse
from pathlib import Path

from .core import DATASETS, NFES
from .summarize import read_csv


def write_rows(dest, name, rows):
    (dest / f"{name}.tex").write_text(
        "".join((r if isinstance(r, str) else " & ".join(r) + r" \\") + "\n" for r in rows),
        encoding="utf-8")


def value(row, metric="mmd2", scale=1000, digits=3, sd=False):
    avg = row[metric + "_mean"] * scale
    text = f"{avg:.{digits}f}"
    if sd:
        spread = row[metric + "_sd"] * scale
        text += rf"\,{{\pm}}\,{spread:.{digits}f}"
    return "$" + text + "$"


def tables(root: Path, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    main = {(r["data"], r["sampler"], r["nfe"]): r for r in read_csv(root / "summary.csv")
            if r["sampler"] != "start"}
    oracle = {(r["data"], r["sampler"], r["nfe"]): r
              for r in read_csv(root / "oracle_summary.csv")}
    boundary = {r["sampler"]: r for r in read_csv(root / "boundary_summary.csv")}

    rows = []
    for k in NFES:
        line = [str(k)]
        for d in DATASETS:
            for s in ("ddim", "fm"):
                line.append(value(main[d, s, k], digits=2 if k < 8 else 3, sd=True))
        for s in ("ddim", "fm"):
            line.append(value(main["moons", s, k], "ms", 1, 2, sd=True))
        rows.append(line)
    write_rows(dest, "baseline", rows)

    names = {"ddim": "DDIM", "fm": "FM Euler", "ddim_step": "DDIM 逐步",
             "ddim_end": "DDIM 末端", "fm_end": "FM 末端", "fm_step": "FM 逐步",
             "fm_mid": "FM 中点", "fm_angle": "FM 等角", "fm_match": "FM 对齐"}
    rows = []
    for s in ("ddim", "ddim_step", "ddim_end", "fm", "fm_step", "fm_end", "fm_mid"):
        if s in ("fm", "fm_mid"):
            rows.append(r"\midrule")
        line = [names[s]]
        for d in DATASETS:
            r = main[d, s, 8]
            line.extend([value(r, digits=3), value(r, "sw1", 1), value(r, "rms", 1),
                         value(r, "leak", 100, 2)])
        rows.append(line)
    write_rows(dest, "ablation", rows)

    rows = []
    for s in ("ddim", "fm", "fm_angle", "fm_match"):
        line = [names[s]]
        for k in (4, 8):
            line.extend(value(main[d, s, k], digits=2 if k == 4 else 3) for d in DATASETS)
        rows.append(line)
    write_rows(dest, "grid", rows)

    rows = []
    for s in ("ddim", "ddim_step", "fm", "fm_step", "fm_mid"):
        if s == "fm":
            rows.append(r"\midrule")
        rows.append([names[s], value(boundary[s], "wrong", 100, 2),
                     value(boundary[s], "outside", 100, 2),
                     value(boundary[s], "leak", 100, 2, sd=True)])
    write_rows(dest, "boundary", rows)

    rows = []
    for d, label in zip(DATASETS, ("双月", "棋盘格")):
        if rows:
            rows.append(r"\midrule")
        for k in (4, 8, 16):
            line = [label if k == 8 else "", str(k)]
            for s in ("ddim", "ddim_first", "fm_match", "fm_match_first"):
                line.append(value(oracle[d, s, k], "endpoint_rmse", 1))
            rows.append(line)
    write_rows(dest, "first", rows)

    rows = []
    for d, label in zip(DATASETS, ("双月", "棋盘格")):
        for s in ("ddim", "fm"):
            rows.append([label, names[s]] +
                        [value(main[d, s + "_step", k], sd=True) for k in (4, 8)])
    write_rows(dest, "corrected", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("run"))
    p.add_argument("--dest", type=Path)
    args = p.parse_args()
    tables(args.root, args.dest or args.root / "tables")


if __name__ == "__main__":
    main()
