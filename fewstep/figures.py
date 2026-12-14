"""Rebuild every paper figure from the supplied weights and measured tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np

from .boundary import violation_masks
from .core import DATASETS, EDGE, MODELS, NFES, SEEDS, cpu_setup, read_model
from .evaluate import EVAL_SIZE, holdout
from .samplers import DDIM, FM, FM_STEP, MID, sample
from .summarize import read_csv

WIDE, NARROW = 6.875, 3.28125
BLUE, RED, GREEN, PURPLE = "#006CA8", "#C74D05", "#008269", "#73429A"
INK, GRAY, LINE = "#202E3A", "#6D7881", "#C9D0D5"
STYLE = {
    "ddim": ("DDIM", BLUE, "o", "-"),
    "fm": ("FM Euler", RED, "s", "--"),
    "ddim_step": ("DDIM + step", PURPLE, "^", "-."),
    "fm_step": ("FM + step", GREEN, "D", ":"),
    "fm_mid": ("FM midpoint", INK, "v", "-")
}
matplotlib.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.6, "axes.titlesize": 8.3,
    "axes.titleweight": "bold", "axes.labelsize": 7.4, "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9, "axes.linewidth": .58, "lines.linewidth": 1.0,
    "axes.labelcolor": INK, "text.color": INK, "axes.edgecolor": GRAY,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.6,
    "ytick.major.size": 2.6, "xtick.major.width": .55, "ytick.major.width": .55,
    "axes.spines.top": False, "axes.spines.right": False,
    "mathtext.fontset": "dejavusans", "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 450,
})


def export(fig, dest: Path, name: str):
    fig.savefig(dest / f"{name}.pdf", metadata={"Creator": "Matplotlib", "CreationDate": None})
    fig.savefig(dest / f"{name}.png", dpi=300)
    plt.close(fig)


def scatter_frame(ax, extent, kind=None, shade=False):
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), xticks=[], yticks=[])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(LINE)
        spine.set_linewidth(.5)
    if kind == "checker":
        for i in range(4):
            for j in range(4):
                if (i + j) % 2 == 0:
                    xy = (EDGE * (i - 2) / 2, EDGE * (j - 2) / 2)
                    ax.add_patch(Rectangle(xy, EDGE/2, EDGE/2, lw=.35,
                                           facecolor="#E4EBF0" if shade else "none",
                                           edgecolor="#A4AFB8", zorder=-3))


def panel_points(root: Path, kind: str, seed: int = SEEDS[0]):
    z, ref, _ = holdout(kind, seed, EVAL_SIZE)
    nets = {m: read_model(root / "weights" / f"{kind}_{m}_{seed}.pt") for m in MODELS}
    return z, ref.numpy(), nets


def boundary_example(root, dest, stats):
    batches = {FM_STEP: [], MID: []}
    for seed in SEEDS:
        z, _, nets = panel_points(root, "checker", seed)
        for spec in batches:
            batches[spec].append(sample(nets["fm"], z, spec, 8).numpy()[:256])
    fig, axes = plt.subplots(1, 2, figsize=(NARROW, 1.95))
    fig.subplots_adjust(left=.014, right=.986, top=.867, bottom=.12, wspace=.085)
    for ax, (spec, parts) in zip(axes, batches.items()):
        points = np.concatenate(parts)
        row = stats["checker", spec.name, 8]
        outer, wrong = violation_masks(points.astype(float))
        bad = outer | wrong
        scatter_frame(ax, 2.36, "checker", True)
        ax.scatter(*points[~bad].T, s=.75, c=BLUE, alpha=.58, lw=0)
        ax.scatter(*points[bad].T, s=4, c="#AB330A", marker="x", lw=.5)
        ax.set_title(STYLE[spec.name][0], pad=3)
        ax.text(.5, -.044, f"{100 * row['leak_mean']:.2f}% invalid",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.5)
    export(fig, dest, "boundary")


def trajectories(root, dest):
    fig, axes = plt.subplots(1, 4, figsize=(WIDE, 1.97))
    fig.subplots_adjust(left=.018, right=.985, top=.855, bottom=.054, wspace=.12)
    for j, kind in enumerate(DATASETS):
        z, ref, nets = panel_points(root, kind)
        # Limit overplotting using only the starting noise, never the endpoints.
        angles = np.arctan2(z[:, 1].numpy(), z[:, 0].numpy()) + np.pi
        sector = np.floor(6 * angles / np.pi).astype(int) % 12
        radii = np.linalg.norm(z.numpy(), axis=1)
        chosen = [np.flatnonzero((sector == i) & (radii > 1) & (radii < 2))[0]
                  for i in range(12)]
        for k, spec in enumerate((DDIM, FM)):
            ax = axes[2*j + k]
            name, color = STYLE[spec.name][:2]
            trace = sample(nets[spec.model], z, spec, 8, trace=True).numpy()
            scatter_frame(ax, 2.35, kind)
            ax.scatter(*ref[:2600].T, c="#A5B1BB", s=.65, alpha=.32, lw=0, zorder=-2)
            for line in trace[:, chosen, :].transpose(1, 0, 2):
                ax.plot(*line.T, color=color, lw=.8, marker=".", markersize=1.65)
                ax.scatter(*line[0], edgecolor=INK, marker="o", s=10, lw=.62,
                           facecolor="white", zorder=4)
                ax.scatter(*line[-1], c=color, edgecolor="white", marker="^",
                           s=17, lw=.35, zorder=5)
            ax.set_title(f"{name}  /  {kind}", pad=3, fontsize=7.9)
    export(fig, dest, "trajectories")


def clouds(root, dest):
    columns = [(None, None, "Reference"), (DDIM, 4, "DDIM 4"), (FM, 4, "FM 4"),
               (FM_STEP, 4, "FM + step 4"), (DDIM, 16, "DDIM 16"), (FM, 16, "FM 16")]
    fig, axes = plt.subplots(2, len(columns), figsize=(WIDE, 2.43))
    fig.subplots_adjust(left=.04, right=.995, top=.89, bottom=.012, wspace=.065, hspace=.06)
    for row, kind in enumerate(DATASETS):
        z, ref, nets = panel_points(root, kind)
        for j, (spec, nfe, title) in enumerate(columns):
            ax = axes[row, j]
            color = INK if spec is None else STYLE[spec.name][1]
            x = ref if spec is None else sample(nets[spec.model], z, spec, nfe).numpy()
            scatter_frame(ax, 2.25, kind)
            ax.scatter(*x[:2000].T, color=color, alpha=.62, lw=0, s=.50)
            if row == 0:
                ax.set_title(title, fontsize=7.4, pad=3)
            if j == 0:
                ax.set_ylabel(kind.capitalize(), labelpad=3, weight="bold")
    export(fig, dest, "samples")


def tidy(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE4E7", lw=.45)
    ax.tick_params(pad=2.2)


def tradeoff(dest, stats):
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.32))
    fig.subplots_adjust(left=.069, right=.985, bottom=.196, top=.76, wspace=.36)
    methods = ("ddim", "fm", "ddim_step", "fm_step")
    x = np.array(NFES)
    for i, ax in enumerate(axes):
        kind = DATASETS[i % 2]
        col = "ms" if i == 2 else "mmd2"
        scale = 1 if i == 2 else 1000
        tidy(ax)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(.84, 79)
        ax.set_xticks(x, [str(k) for k in x])
        ax.set_xlabel("NFE", labelpad=2)
        ax.set_title(["(a)  Moons", "(b)  Checkerboard", "(c)  Time per batch"][i],
                     loc="left", pad=5, fontsize=8)
        if i != 2:
            ax.set_ylim(.22, 1200)
            ax.set_yticks([.3, 1, 10, 100, 1000], ["0.3", "1", "10", "100", "1000"])
            ref = stats[kind, "real", 0]["mmd2_mean"] * scale
            ax.axhline(ref, color=GRAY, lw=.8, ls=(0, (3, 2)), zorder=1)
            if i == 0:
                ax.set_ylabel(r"$10^3$ MMD$^2$", labelpad=1)
        else:
            ax.set_ylim(.8, 160)
            ax.set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
            ax.set_ylabel("ms", labelpad=1)
        ax.yaxis.set_minor_locator(NullLocator())
        for j, method in enumerate(methods if i < 2 else methods[:2]):
            label, color, marker, linestyle = STYLE[method]
            rows = [stats[kind, method, k] for k in x]
            y = np.array([r[col+"_mean"] for r in rows]) * scale
            sd = np.array([r[col+"_sd"] for r in rows]) * scale
            ax.errorbar(x, y, yerr=sd, label=label, color=color, ls=linestyle,
                        lw=1.05, elinewidth=.68, capsize=1.75, capthick=.65, marker=marker,
                        ms=4.6 if i == 2 and j == 0 else 3.2, mew=.8,
                        mfc="white" if j % 2 == 0 else color, zorder=3+j)
    handles = [Line2D([], [], marker=m, label=lab, color=c, lw=1.1, ls=l, ms=3.5,
                      mfc="white" if j % 2 == 0 else c, mew=.8)
               for j, (lab, c, m, l) in enumerate(STYLE[k] for k in methods)]
    handles.append(Line2D([], [], lw=.85, ls=(0, (3, 2)), color=GRAY, label="Real vs. real"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, 1.01), ncol=5,
               columnspacing=1.55, handletextpad=.55, handlelength=2.2, fontsize=7.5)
    export(fig, dest, "tradeoff")


def sensitivity(dest, rows):
    fig, ax = plt.subplots(figsize=(NARROW, 1.88))
    fig.subplots_adjust(left=.157, right=.98, top=.825, bottom=.244)
    tidy(ax)
    for kind, color, marker, label in (("moons", BLUE, "o", "Moons"),
                                       ("checker", RED, "s", "Checkerboard")):
        sub = sorted([r for r in rows if r["data"] == kind and r["nfe"] == 8
                      and r["sampler"] in ("ddim", "start")], key=lambda r: r["a0"])
        xs = [r["a0"] for r in sub]
        ax.errorbar(xs, [r["mmd2_mean"] * 1000 for r in sub],
                    yerr=[r["mmd2_sd"] * 1000 for r in sub], marker=marker,
                    ms=3.4, capsize=2, label=label, color=color,
                    ls="-" if kind == "moons" else "--", mfc="white", elinewidth=.8)
    ax.set_xscale("log")
    ax.set_xticks(xs, ["0.005", "0.01", "0.02", "0.05", "0.1", "0.2"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(0, 16)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_xlabel(r"Initial signal $a_0$  (DDIM, NFE = 8)", labelpad=2)
    ax.set_ylabel(r"$10^3$ MMD$^2$", labelpad=2)
    ax.axvline(.02, color=GRAY, ls=":", lw=.8)
    ax.legend(ncol=2, bbox_to_anchor=(.5, 1.02), loc="lower center", fontsize=7.1,
              columnspacing=1.4, borderaxespad=0)
    export(fig, dest, "sensitivity")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("run"))
    p.add_argument("--dest", type=Path)
    args = p.parse_args()
    cpu_setup()
    root = args.root
    dest = args.dest or root / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    rows = read_csv(root / "summary.csv")
    stats = {(r["data"], r["sampler"], r["nfe"]): r
             for r in rows if r["sampler"] != "start"}
    boundary_example(root, dest, stats)
    trajectories(root, dest)
    clouds(root, dest)
    tradeoff(dest, stats)
    sensitivity(dest, rows)
    print("Wrote figures to", dest)


if __name__ == "__main__":
    main()
