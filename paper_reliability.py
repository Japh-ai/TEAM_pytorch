# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
"""Reliability diagrams of the exceedance probabilities P(PGA >= threshold).

    python paper_reliability.py [--run experiments/<run>] [--out_dir figures]

For every test record and every stored cutout time (0.5 to 25 s), the
exceedance probability is computed from the predicted Gaussian mixture and
compared with the full-trace PGA. Probabilities from all cutouts are pooled and
grouped into five equal-width bins; each point is the mean predicted
probability against the observed exceedance frequency in its bin, with an exact
binomial 95% interval (shaded); the number of predictions per bin is
printed along the bottom. The
Brier skill score is relative to the base rate. Alpha does not enter:
calibration uses the probabilities themselves.
"""
import argparse
import os
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import beta, norm  # noqa: E402

import evaluation_metrics as em_mod  # noqa: E402
from paper_figures import COL2, PALETTE, PAPER_RC, _save_pdf_png  # noqa: E402

TITLE = "Reliability of the exceedance probabilities"
LEVELS = [("1%g", 0.01), ("2%g", 0.02), ("5%g", 0.05)]
BINS = np.linspace(0, 1, 6)


def exceed_prob(mix, log_thr):
    w, mu, s = mix[..., 0], mix[..., 1], np.clip(mix[..., 2], 1e-4, None)
    return (w * norm.sf((log_thr - mu) / s)).sum(-1)


def clopper_pearson(k, n, a=0.05):
    lo = np.where(k == 0, 0.0, beta.ppf(a / 2, np.maximum(k, 1), n - k + 1))
    hi = np.where(k == n, 1.0, beta.ppf(1 - a / 2, k + 1, np.maximum(n - k, 1)))
    return lo, hi


def fmt_n(n):
    return f"{n / 1000:.0f}k" if n >= 10000 else f"{n:d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="experiments/chile_pga")
    ap.add_argument("--data_path", default="data/chile.hdf5")
    ap.add_argument("--blacklist", default="configs/blacklist_chile.txt")
    ap.add_argument("--split", default="test_2014")
    ap.add_argument("--out_dir", default="figures")
    args = ap.parse_args()

    pkl = os.path.join(args.run, "evaluation", "test", "predictions_fullcrossings.pkl")
    with open(pkl, "rb") as f:
        times, _, _, raw, _, _ = pickle.load(f)
    em = em_mod.load_event_metadata_test(args.data_path, args.split)
    y = em_mod.load_full_trace_pga(args.data_path, em, args.blacklist)
    mixes = [np.concatenate([np.asarray(r) for r in raw[k]]) for k in range(len(times))]
    assert all(len(m) == len(y) for m in mixes)

    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update(PAPER_RC)
    fig, axes = plt.subplots(1, len(LEVELS), figsize=(COL2, 2.75),
                             constrained_layout=True, sharey=True)
    c = PALETTE[0]
    for j, ((lab, thr_g), ax) in enumerate(zip(LEVELS, axes)):
        log_thr = np.log10(thr_g * 9.81)
        p = np.concatenate([exceed_prob(m, log_thr) for m in mixes])
        obs = np.tile((y >= log_thr).astype(float), len(mixes))
        bss = 1 - np.mean((p - obs) ** 2) / np.mean((obs.mean() - obs) ** 2)
        idx = np.clip(np.digitize(p, BINS) - 1, 0, len(BINS) - 2)
        n = np.bincount(idx, minlength=len(BINS) - 1)
        ok = n > 0
        pm = np.bincount(idx, weights=p, minlength=len(BINS) - 1)[ok] / n[ok]
        k = np.bincount(idx, weights=obs, minlength=len(BINS) - 1)[ok]
        fr = k / n[ok]
        lo, hi = clopper_pearson(k, n[ok])

        ax.plot([0, 1], [0, 1], color="0.55", lw=0.8, ls="--", zorder=1)
        ax.fill_between(pm, lo, hi, color=c, alpha=0.18, lw=0, zorder=2)
        ax.plot(pm, fr, "o-", color=c, ms=4, lw=1.3, markeredgecolor="black",
                markeredgewidth=0.3, zorder=3)
        centers = 0.5 * (BINS[1:] + BINS[:-1])
        for x, nn in zip(centers[ok], n[ok]):
            ax.text(x, 0.025, f"n={fmt_n(int(nn))}", fontsize=6.3, color="0.35",
                    ha="center", va="bottom", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                              alpha=0.8))
        ax.text(0.04, 0.96, f"BSS = {bss:.2f}", transform=ax.transAxes,
                fontsize=7.5, ha="left", va="top")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_box_aspect(1)
        ax.set_title(lab, fontsize=8.5, fontweight="bold", pad=3)
        ax.grid(True, alpha=0.25, linewidth=0.4)
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel("Predicted probability", fontsize=8)
        if j == 0:
            ax.set_ylabel("Observed frequency", fontsize=8)
    fig.suptitle(TITLE, fontsize=9.5, fontweight="bold")
    os.makedirs(args.out_dir, exist_ok=True)
    _save_pdf_png(fig, args.out_dir, "fig_reliability")


if __name__ == "__main__":
    main()
