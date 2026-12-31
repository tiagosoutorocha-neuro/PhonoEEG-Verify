"""Supplementary views of three Kara One records. No fitting."""

from pathlib import Path
import numpy as np
from . import figures as f
from rq5plus.release import read


def intervals_figure(out):
    g = read("kara_gaps")
    a1 = g[g.participant.eq("MM16")].dropna(subset=["gap_stop"])
    a2 = g[g.participant.eq("MM20")].dropna(subset=["gap_stop"])
    a3 = g[g.participant.eq("P02") & g.slot.eq(2)]
    repeats = read("probe_repetitions")
    fig = f.plt.figure(figsize=(9.6, 7.25))
    f.heading(
        fig,
        "Kara One | Which intervals need review?",
        "The gap analysis assumes the order clearing, first slot, thinking, second slot. The last unbounded gap is omitted.",
    )
    gs = fig.add_gridspec(
        2, 2, left=0.105, right=0.96, top=0.815, bottom=0.17, hspace=0.69, wspace=0.43
    )
    a, b, c, d = [fig.add_subplot(k) for k in gs]
    f.panel(a, "A", "MM16   Row displacement")
    a.step(a1.position, a1.unique_row_difference, color=f.BLUE, where="mid", lw=1.7)
    a.axvline(28, color=f.MUTED, ls=":", lw=0.9)
    a.text(
        36,
        0.44,
        "Rows 28–263 require the next entry\nunder the assumed phase order.",
        color=f.INK,
        fontsize=8.6,
        va="center",
    )
    a.set_ylim(-0.2, 1.23)
    a.set_yticks([0, 1], ["0", "+1"])
    a.set_xlabel("Expected row in speaking_inds")
    a.set_ylabel("Matching row minus expected")
    a.set_xticks([1, 28, 80, 160, 240])
    a.set_xlim(0, 266)
    f.panel(b, "B", "MM20   Reused source intervals")
    b.step(a2.position, a2.candidates, where="mid", color=f.TEAL, lw=1.8)
    b.fill_between(
        a2.position,
        1,
        a2.candidates,
        where=a2.candidates.eq(2),
        step="mid",
        color=f.BLUE,
        alpha=0.12,
    )
    b.fill_between(
        a2.position,
        1,
        a2.candidates,
        where=a2.candidates.eq(0),
        step="mid",
        color=f.ORANGE,
        alpha=0.18,
    )
    b.text(122, 1.51, "Two copies", ha="center", fontsize=8.6, color=f.BLUE)
    b.text(202, 0.48, "No entry", ha="center", fontsize=8.6, color=f.ORANGE)
    b.set_ylim(-0.25, 2.25)
    b.set_yticks([0, 1, 2])
    b.set_xticks([1, 83, 163, 243])
    b.set_xlim(0, 266)
    b.set_xlabel("Expected row in speaking_inds")
    b.set_ylabel("Entries in the same gap")
    f.panel(c, "C", "P02   Length of the second slot")
    z = a3.length / 1000
    c.vlines(a3.trial, 0, z, colors=np.where(z > 10, f.ORANGE, f.BLUE), lw=1.1)
    c.scatter(a3.trial, z, c=np.where(z > 10, f.ORANGE, f.BLUE), s=7)
    c.set_xlim(0, 170)
    c.set_xticks([1, 41, 81, 121, 161])
    c.set_ylim(0, 180)
    c.set_ylabel("Duration (seconds)")
    c.set_xlabel("Trial position")
    c.text(116, 158, "159.531 s", ha="right", fontsize=8.6, color=f.ORANGE)
    f.panel(d, "D", "MM20   Sensitivity to split choice")
    d.axvline(0, color=f.MUTED, ls="--", lw=1)
    for j, (key, col) in enumerate([("Logistic", f.TEAL), ("1-NN", f.BLUE)]):
        vals = repeats[repeats.model == key].delta.to_numpy()
        jitter = np.random.default_rng(51).uniform(-0.17, 0.17, len(vals))
        d.scatter(vals, j + jitter, s=11, alpha=0.5, c=col, lw=0)
        x = np.median(vals)
        d.vlines(x, j - 0.24, j + 0.24, color=f.INK, lw=1.9)
        d.text(x, j + 0.30, f"{x:+.2f} pp", fontsize=8.4, color=f.INK, ha="center")
    d.set_ylim(-0.45, 1.63)
    d.set_yticks([0, 1], ["Logistic", "1-NN"])
    d.set_xlim(-2, 31)
    d.set_xlabel("Exposed minus purged accuracy (pp)")
    for ax in [a, b, c]:
        ax.grid(axis="y", color=f.GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    fig.text(
        0.035,
        0.066,
        "A–C describe file structure. A long interval may include a pause. No timestamps or speech labels were corrected.",
        fontsize=8.6,
        color=f.MUTED,
    )
    f.footer(
        fig,
        "D shows 50 splits of one recording. The vertical bars mark medians. Each comparison uses matched training counts and identical test rows.",
    )
    f.save(fig, Path(out), "FigS1_RQ5_intervals")


if __name__ == "__main__":
    intervals_figure(Path("outputs/manuscript/figures"))
