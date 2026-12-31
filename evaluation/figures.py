"""Recreate the external audit, resource benchmark and synthesis figures."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from manuscript.figures import BLUE, TEAL, ORANGE, INK, GRID


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(
            out / (name + "." + ext),
            dpi=350,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.18,
        )
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def plot(base, out):
    d = pd.concat(
        [pd.read_csv(base / ds / "paired_effects.csv") for ds in ["kara", "ugr"]]
    )
    fig, axes = plt.subplots(
        1, 2, figsize=(8.4, 4.2), sharey=True, layout="constrained"
    )
    models = ["log power", "OAS", "alpha+beta"]
    conditions = [
        "shift_-500",
        "shift_+500",
        "jitter",
        "flips_20",
        "copies_20",
        "combined",
    ]
    for ax, (name, g) in zip(axes, d.groupby("dataset")):
        for k, (m, c, mark) in enumerate(
            zip(models, [BLUE, TEAL, ORANGE], ["o", "s", "^"])
        ):
            sub = g[g.model == m].set_index("condition").loc[conditions]
            ax.errorbar(
                sub.delta,
                np.arange(6)[::-1] + 0.21 * (1 - k),
                xerr=[sub.delta - sub.lo, sub.hi - sub.delta],
                fmt=mark,
                ms=4,
                color=c,
                lw=1,
                label=m,
            )
        ax.set_title(f"{name}    n = {int(g.participants.iloc[0])}", loc="left", pad=12)
        ax.set_yticks(
            np.arange(6)[::-1],
            [
                "500 ms earlier",
                "500 ms later",
                "Variable shift",
                "Label flips (20%)",
                "Heavy copying",
                "Combined",
            ],
        )
        ax.axvline(0, color=INK, ls=":", lw=0.9)
        style(ax)
        ax.set_xlabel("Change in balanced accuracy (pp)")
        ax.set_xlim(-30, 60)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8)
    save(fig, out, "Fig11_controlled_effects")
    b = pd.read_csv(base / "cost/benchmark_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.35), layout="constrained")
    order = ["small", "medium", "large"]
    for ax, (metric, label) in zip(
        axes,
        [
            ("median_s", "Search time (s, log scale)"),
            ("peak_MiB", "Process peak RSS (MiB, log scale)"),
        ],
    ):
        for i, (m, c, mark) in enumerate(
            zip(
                ["MNE", "Neo", "NumPy", "PhonoEEG-Verify"],
                [ORANGE, TEAL, "#82679a", BLUE],
                ["o", "D", "s", "^"],
            )
        ):
            z = (
                b[(b.tier == "search") & (b.method == m) & (b.workers == 1)]
                .set_index("workload")
                .loc[order]
            )
            ax.plot(
                np.arange(3) + 0.045 * (i - 1.5),
                z[metric],
                marker=mark,
                color=c,
                label=m,
                ms=5,
                lw=1.2,
            )
        ax.set_yscale("log")
        ax.set_xticks(range(3), ["Small", "Medium", "Large"])
        ax.set_title(label, loc="left", pad=10)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    save(fig, out, "Fig12_computational_cost")
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7.9, 4.8),
        layout="constrained",
        gridspec_kw={"height_ratios": [1, 1.5]},
    )
    ax = axes[0]
    total = 3393
    ax.barh([0], [2449], color=TEAL, height=0.42)
    ax.barh([0], [944], left=2449, color=ORANGE, height=0.42)
    for x, txt in [(1224, "2,449 aligned"), (2921, "944 shifted")]:
        ax.text(x, 0, txt, ha="center", va="center", color="white", weight="bold")
    ax.set_xlim(0, total)
    ax.axis("off")
    ax.set_title("MSEEG    |    Source alignment across 3,393 epochs", loc="left")
    e = pd.read_csv(base.parent / "estimates.csv").iloc[0]
    cp = pd.read_csv(base.parent / "rq5_extended/cp_summary.csv").iloc[1]
    eff = [(e.value, e.ci_low, e.ci_high), (cp.delta, cp.lo, cp.hi)]
    for g in ["Kara One", "UGR-MINDVOICE"]:
        r = (
            pd.read_csv(base / "exposure_summary.csv")
            .query("dataset==@g and rate==10")
            .iloc[0]
        )
        eff.append((r.delta, r.lo, r.hi))
    ax = axes[1]
    style(ax)
    ax.axvline(0, color=INK, ls=":", lw=1)
    for y, (v, l, h) in zip([3, 2, 1, 0], eff):
        ax.errorbar(
            v,
            y,
            xerr=[[v - l], [h - v]],
            color=BLUE if y >= 2 else ORANGE,
            fmt="o",
            capsize=3,
        )
        ax.text(h + 1, y, f"{v:+.2f}", va="center")
    ax.set_yticks(
        [3, 2, 1, 0],
        [
            "MSEEG   ·   reconstruction",
            "3M-CPSEED   ·   clock choice",
            "Kara One   ·   10% exposed",
            "UGR-MINDVOICE   ·   10% exposed",
        ],
    )
    ax.set_ylim(-0.55, 3.55)
    ax.set_xlim(-10, max(q[2] for q in eff) + 10)
    ax.set_title("Paired changes by experiment", loc="left", pad=10)
    ax.set_xlabel("Change in balanced accuracy (percentage points)")
    save(fig, out, "Fig13_synthesis")
    fig, ax = plt.subplots(figsize=(6.5, 3.4), layout="constrained")
    for k, (name, t) in enumerate(
        pd.read_csv(base / "exposure_summary.csv").groupby("dataset")
    ):
        ax.errorbar(
            t.rate + (0.18 if k else -0.18),
            t.delta,
            yerr=[t.delta - t.lo, t.hi - t.delta],
            fmt="s-" if k else "o-",
            color=TEAL if k else BLUE,
            label=name,
            capsize=4,
        )
    ax.legend(frameon=False)
    ax.set_xticks([5, 10, 20], ["5%", "10%", "20%"])
    ax.set_ylim(0, 14)
    ax.set_xlim(3, 22)
    ax.grid(axis="y", color=GRID)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Target fraction of test trials copied into training")
    ax.set_ylabel("Apparent gain in balanced accuracy (pp)")
    save(fig, out, "Fig14_exposure")


if __name__ == "__main__":
    plot(Path("results/final"), Path("outputs/final"))
