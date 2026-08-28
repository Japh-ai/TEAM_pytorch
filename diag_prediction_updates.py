#!/usr/bin/env python
# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
"""How the PGA prediction is revised as each station's P-wave arrives.

Three curves per panel:
  band    interquartile range of the predicted PGA distribution. Narrowing =
          the model becoming more certain.
  line    the (1-alpha) quantile, i.e. the decision statistic actually used to
          issue warnings.
  grey    running maximum of the recorded horizontal trace, so the reader can
          see the prediction against what the station went on to feel.

Example:
  python diag_prediction_updates.py \
      --dense <run>/evaluation/test/dense_preds_waveform.pkl \
      --event 75757 \
      --data_path data/chile.hdf5 \
      --blacklist configs/blacklist_chile.txt \
      --output <run>/evaluation/test/metrics/paper/fig_prediction_updates
"""

import argparse
import pickle
import string

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import norm

from paper_figures import PAPER_RC

SR = 100.0            # sampling rate, Hz
TIME_BEFORE = 5.0     # seconds of record before the earliest network P-arrival
G = 9.81              # m/s^2


def gmm_quantile(w, mu, sig, q, n_grid=4000):
    """The q-quantile of a Gaussian mixture, by inverting a gridded CDF."""
    lo = float(mu.min() - 4 * sig.max())
    hi = float(mu.max() + 4 * sig.max())
    xs = np.linspace(lo, hi, n_grid)
    cdf = np.sum(w[:, None] * norm.cdf(
        (xs[None, :] - mu[:, None]) / np.maximum(sig, 1e-6)[:, None]), axis=0)
    i = int(np.searchsorted(cdf, q, side="left"))
    i = max(1, min(i, n_grid - 1))
    t = (q - cdf[i - 1]) / (cdf[i] - cdf[i - 1] + 1e-12)
    return float(xs[i - 1] + t * (xs[i] - xs[i - 1]))


def hypocentral_km(sta_lat, sta_lon, ev_lat, ev_lon, depth_km):
    """Great-circle epicentral distance combined with depth."""
    r = 6371.0
    p1, p2 = np.radians(sta_lat), np.radians(ev_lat)
    dp = p2 - p1
    dl = np.radians(ev_lon - sta_lon)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    surf = 2 * r * np.arcsin(np.sqrt(a))
    return float(np.sqrt(surf ** 2 + depth_km ** 2))

C_PRED = "#0072B2"     # blue -- prediction
C_BAND = "#9ecae1"     # lighter blue -- uncertainty band
C_OBS = "#555555"      # recorded running max
C_THR = "#B2182B"      # threshold
C_ARR = "#9e9e9e"      # station P-arrivals


_PCT_TICKS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)


def _pct_g_axis(ax, lo, hi):
    """Label a log10(m s^-2) axis in per-cent of g."""
    vals, labs = [], []
    for pct in _PCT_TICKS:
        y = np.log10(pct / 100.0 * G)
        if lo <= y <= hi:
            vals.append(y)
            labs.append(f"{pct:g}")
    if len(vals) >= 2:
        ax.set_yticks(vals)
        ax.set_yticklabels(labs)


def quantile_traces(P, j, qs):
    """Quantiles ``qs`` of station ``j``'s mixture at every time step."""
    out = np.empty((len(qs), P.shape[0]))
    for k in range(P.shape[0]):
        w = P[k, j, :, 0]
        w = w / w.sum()
        mu, sig = P[k, j, :, 1], P[k, j, :, 2]
        for iq, q in enumerate(qs):
            out[iq, k] = gmm_quantile(w, mu, sig, q)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dense", required=True,
                   help="pkl from dense_preds_waveform_fig.py")
    p.add_argument("--event", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--blacklist", default=None)
    p.add_argument("--output", required=True, help="output stem, no extension")
    p.add_argument("--alpha", type=float, default=0.90,
                   help="""warning confidence; the plotted decision quantile is
                        1-alpha. Default 0.90 is this model's F1-optimal
                        alpha at the 1%%g threshold in BOTH scoring views.""")
    p.add_argument("--threshold_g", type=float, default=0.01)
    p.add_argument("--n_stations", type=int, default=4,
                   help="how many target stations to draw, nearest first")
    p.add_argument("--stations", default=None,
                   help="comma-separated station codes, overrides --n_stations")
    args = p.parse_args()

    q_dec = round(1.0 - args.alpha, 6)
    log_thr = np.log10(args.threshold_g * G)

    bl = set()
    if args.blacklist:
        with open(args.blacklist) as fh:
            bl = {ln.strip() for ln in fh
                  if ln.strip() and not ln.strip().startswith("#")}

    with h5py.File(args.data_path, "r") as f:
        g = f["data"][args.event]
        wav_all = g["waveforms"][...]
        picks = g["p_picks"][...]
        names_raw = [s.decode() if isinstance(s, bytes) else s
                     for s in g["stations"][...]]
        coords = g["coords"][...]

    keep = [i for i, s in enumerate(names_raw) if s not in bl]
    names = [names_raw[i] for i in keep]
    wav_all, picks, coords = wav_all[keep], picks[keep], coords[keep]
    p_rel = (picks - picks.min()) / SR

    em = pd.read_hdf(args.data_path, "metadata/event_metadata")
    row = em[em["event_id"].astype(str) == str(args.event)].iloc[0]
    mag, depth = float(row["magnitude"]), float(row["depth_km"])
    ot = pd.to_datetime(row["origin_time"])
    dist_km = {n: hypocentral_km(coords[i, 0], coords[i, 1],
                                 row["latitude"], row["longitude"], depth)
               for i, n in enumerate(names)}

    d = pickle.load(open(args.dense, "rb"))
    t = np.asarray(d["times"])
    if args.event not in d["preds"]:
        raise SystemExit(f"event {args.event} not in {args.dense}; "
                         f"available: {sorted(d['preds'])}")
    P = d["preds"][args.event]

    if args.stations:
        show = [s for s in args.stations.split(",") if s]
        missing = [s for s in show if s not in names]
        if missing:
            raise SystemExit(f"not in this event: {missing}")
    else:
        show = sorted(names, key=lambda n: dist_km[n])[:args.n_stations]

    arrivals = sorted(zip(names, p_rel), key=lambda x: x[1])
    t_ax = (np.arange(wav_all.shape[1]) - TIME_BEFORE * SR) / SR

    n_rows = len(show)
    with matplotlib.rc_context(PAPER_RC):
        fig, axs = plt.subplots(
            n_rows + 1, 1, figsize=(7.0, 1.40 + 1.55 * n_rows),
            sharex=True, constrained_layout=True,
            gridspec_kw={"height_ratios": [0.95] + [1.0] * n_rows})

        # ---- top strip: how much of the network has reported ---------------
        ax0 = axs[0]
        cnt_t = np.concatenate([[t[0]], [a for _, a in arrivals], [t[-1]]])
        cnt_n = np.concatenate([[sum(a <= t[0] for _, a in arrivals)],
                                np.arange(1, len(arrivals) + 1),
                                [len(arrivals)]])
        ax0.step(cnt_t, cnt_n, where="post", color=C_PRED, lw=1.3)
        rows_y = (-0.45, -1.13, -1.81)
        last_x = [-1e9] * len(rows_y)
        min_gap = 0.055 * (t[-1] - t[0])
        for nm, a in arrivals:
            if a > t[-1]:
                continue
            at_edge = a <= t[0]
            x = max(a, t[0])
            r = next((i for i, lx in enumerate(last_x) if x - lx >= min_gap),
                     int(np.argmin(last_x)))
            last_x[r] = x
            ax0.text(x, rows_y[r], nm.split(".")[-1], fontsize=5.8,
                     color="#444", ha="left" if at_edge else "center",
                     va="bottom", clip_on=False)
        ax0.set_ylabel("stations\nreporting", fontsize=7)
        ax0.set_ylim(-2.15, len(arrivals) + 0.6)
        ax0.set_yticks([1, len(arrivals)])
        ax0.tick_params(axis="both", labelsize=7)
        ax0.grid(True, alpha=0.25, lw=0.4)
        for sp in ("top", "right"):
            ax0.spines[sp].set_visible(False)

        # ---- one panel per target station ----------------------------------
        for ax, sta, letter in zip(axs[1:], show, string.ascii_lowercase):
            j = names.index(sta)
            qs = quantile_traces(P, j, (0.25, q_dec, 0.75))
            q25, qdec, q75 = qs

            wav = wav_all[j]
            i0 = int(np.searchsorted(t_ax, p_rel[j]))
            run_log = np.full(t_ax.shape, np.nan)
            seg = np.sqrt(wav[i0:, 0] ** 2 + wav[i0:, 1] ** 2)
            if seg.size:
                with np.errstate(divide="ignore"):
                    run_log[i0:] = np.log10(
                        np.maximum(np.maximum.accumulate(seg), 1e-6))

            lo = min(float(q25.min()), float(qdec.min()), log_thr) - 0.35
            hi = max(float(q75.max()), log_thr,
                     float(np.nanmax(run_log)) if np.isfinite(run_log).any()
                     else log_thr) + 0.25
            run_draw = np.maximum(run_log, lo + 0.015 * (hi - lo))

            ax.fill_between(t, q25, q75, color=C_BAND, alpha=0.45, lw=0,
                            zorder=1, label="interquartile range")
            ax.plot(t, qdec, "-", color=C_PRED, lw=1.6, zorder=4,
                    label=f"decision quantile: {100*q_dec:.0f}th percentile "
                          f"(α* = {args.alpha:.2f})")
            ax.plot(t_ax, run_draw, "-", color=C_OBS, lw=0.9, alpha=0.85,
                    zorder=3, label="recorded PGA so far (clamped to floor)")
            ax.axhline(log_thr, color=C_THR, ls="--", lw=0.9, zorder=2,
                       label=f"{args.threshold_g*100:g}%g threshold")

            for nm, a in arrivals:
                own = nm == sta
                ax.axvline(a, color=C_ARR, ls=":" if not own else "-",
                           lw=0.6 if not own else 1.0,
                           alpha=0.9, zorder=0)

            ax.set_ylim(lo, hi)
            _pct_g_axis(ax, lo, hi)
            ax.set_ylabel("PGA [%g]", fontsize=8.5)
            ax.tick_params(axis="both", labelsize=7.5)
            ax.grid(True, alpha=0.2, lw=0.4)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.set_title(f"{letter})  {sta}   {dist_km[sta]:.0f} km",
                         loc="left", fontsize=7.5, fontweight="bold", pad=2)

        axs[-1].set_xlim(t[0], t[-1])
        axs[-1].set_xlabel("Time after first network P-arrival [s]",
                           fontsize=8.5)

        axs[1].legend(loc="lower right", fontsize=6.5, framealpha=0.92,
                      edgecolor="gray", handlelength=1.8, borderpad=0.35,
                      labelspacing=0.3)

        fig.suptitle(
            f"Prediction revised as stations report — M{mag:.1f}, "
            f"{depth:.0f} km, {ot.year} {ot.strftime('%B')} {ot.day}",
            fontsize=9.5, fontweight="bold")

        fig.savefig(args.output + ".pdf", bbox_inches="tight")
        fig.savefig(args.output + ".png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    print(f"  Saved → {args.output}.pdf / .png")
    print(f"  event {args.event}  M{mag:.1f}  {len(names)} stations")
    print("  arrivals: " + ", ".join(
        f"{n.split('.')[-1]}@{a:.1f}s" for n, a in arrivals))


if __name__ == "__main__":
    main()
