"""Figures are derived solely from the per-person outputs and the simulation logs."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .acquire import OUT


def figures():
    root = OUT / "pilot"
    out = OUT / "figures"
    out.mkdir(exist_ok=True, parents=True)
    ink = "#132e44"
    teal = "#087b73"
    orange = "#c95925"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": "#c6d2db",
            "axes.titleweight": "bold",
            "axes.titlepad": 12,
        }
    )

    def finish(fig, name):
        fig.savefig(
            out / (name + ".png"), dpi=180, bbox_inches="tight", facecolor="white"
        )
        plt.close(fig)

    if (root / "subject.csv").exists():
        d = pd.read_csv(root / "subject.csv")
        fig, (ax, bx) = plt.subplots(
            1,
            2,
            figsize=(11.5, 4.2),
            layout="constrained",
            gridspec_kw={"width_ratios": [1, 1.3]},
        )
        ax.set_title("A   B/F transfer by participant", loc="left")
        y = np.arange(len(d))
        for k, z in d.iterrows():
            ax.plot([z.bf_a_u, z.bf_u_a], [k, k], color="#a2b3c1", lw=2)
        for key, label, c, m in [
            ("bf_a_u", "A → U", teal, "o"),
            ("bf_u_a", "U → A", orange, "x"),
        ]:
            ax.scatter(d[key], y, label=label, color=c, s=55, marker=m, zorder=3)
        ax.axvline(0.5, ls="--", color=ink, lw=1)
        ax.set_yticks(y, [f"S{s}  (n={n})" for s, n in zip(d.s, d.n_trials)])
        ax.set_ylim(5.1, -0.6)
        ax.set_xlim(0.30, 0.77)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(
            loc="lower left",
            ncol=2,
            frameon=True,
            facecolor="white",
            framealpha=1,
            edgecolor="none",
        )
        ax.set_xlabel("Balanced accuracy")
        z = pd.read_csv(root / "estimates.csv", index_col=0).loc[
            [
                "cross",
                "posicao_linear",
                "posicao_discreta",
                "OAS32_200ms_antes",
                "OAS32_200ms_depois",
            ]
        ]
        bx.set_title("B   Pilot results and controls", loc="left")
        for i, r in enumerate(z.itertuples()):
            c = teal if i == 0 else ink
            bx.plot([r.lo, r.hi], [i, i], lw=2, color=c)
            bx.scatter(r.mean, i, color=c, s=42)
            bx.text(0.705, i, f"{100 * r.mean:.1f}%", va="center", color=c)
        bx.axvline(0.5, ls="--", color=ink, lw=1)
        bx.set_yticks(
            y,
            [
                "EEG · 1 s",
                "Linear position",
                "Categorical position",
                "Before · 200 ms",
                "After · 200 ms",
            ],
        )
        bx.set_ylim(5.1, -0.6)
        bx.set_xlim(0.3, 0.79)
        bx.xaxis.set_major_formatter(PercentFormatter(1))
        bx.set_xlabel("Participant mean and descriptive 95% CI")
        finish(fig, "pilot")
        a = pd.read_csv(root / "trials.csv.gz")
        tab = pd.crosstab(a.s, a.state).reindex(
            columns=["agree", "disagree", "suspected", "unverified"], fill_value=0
        )
        fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
        left = np.zeros(len(tab))
        for k, label, c in zip(
            tab,
            ["Aligned", "Shifted", "Suspected", "Unverified"],
            [teal, orange, "#e9b654", "#ccd9e2"],
        ):
            ax.barh(range(len(tab)), tab[k], left=left, color=c, label=label)
            for j, h in enumerate(tab[k]):
                if h > 35:
                    ax.text(
                        left[j] + h / 2,
                        j,
                        str(h),
                        ha="center",
                        va="center",
                        color="white" if k in ["agree", "disagree"] else ink,
                    )
            left += tab[k].to_numpy()
        ax.set_yticks(range(len(tab)), ["S" + str(s) for s in tab.index])
        ax.invert_yaxis()
        ax.set_title(
            "Historical alignment audit of 3,393 epochs", loc="left"
        )
        ax.set_xlabel("Imagined speech epochs")
        ax.legend(ncol=4, frameon=False, bbox_to_anchor=(0, -0.16), loc="upper left")
        finish(fig, "alignment")
    if (OUT / "sim_signals.csv").exists():
        z = pd.read_csv(OUT / "sim_signals.csv", keep_default_na=False, na_values=[""])
        fig, ax = plt.subplots(figsize=(8.6, 4.2), layout="constrained")
        order = ["null", "shared_-20", "shared_-10", "shared_0", "shared_10"]
        for fs, offset, c in [(500, -0.07, teal), (1000, 0.07, orange)]:
            t = z[z.fs == fs].set_index("scenario").loc[order]
            ax.errorbar(
                np.arange(5) + offset,
                t["mean"],
                yerr=[t["mean"] - t.q025, t.q975 - t["mean"]],
                fmt="o-",
                capsize=4,
                label=f"{fs} Hz",
                color=c,
            )
        ax.set_xticks(range(5), ["No signal", "−20 dB", "−10 dB", "0 dB", "+10 dB"])
        ax.set_ylim(0.27, 1.06)
        ax.axhline(0.5, color=ink, ls="--", lw=1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False, loc="lower right")
        ax.set_title("Simulated transfer across vowels and blocks", loc="left")
        ax.set_ylabel("Balanced accuracy")
        ax.set_xlabel(
            "Injected signal level (bars span the 2.5th to 97.5th percentiles)"
        )
        finish(fig, "simulation")
