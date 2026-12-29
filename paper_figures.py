# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
"""
"""
import os
import pickle

import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import norm as sp_norm

from evaluation_metrics import (
    load_full_trace_pga,
    compute_classification_prec_recall,
    compute_prec_recall,
    pr_auc,
)


PAPER_RC = {
    "font.family": "serif",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}
COL2 = 7.0   # double-column width [in]
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442", "#56B4E9"]
THRESHOLD_CMAP = plt.cm.viridis


def _threshold_colors(n):
    return THRESHOLD_CMAP(np.linspace(0.15, 0.88, max(n, 1)))


def _save_pdf_png(fig, paper_dir, stem):
    pdf_path = os.path.join(paper_dir, stem + ".pdf")
    png_path = os.path.join(paper_dir, stem + ".png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {pdf_path}")
    print(f"  Saved → {png_path}")


def _label_to_log_thr(label):
    pct = float(label.replace("%g", "").strip())
    return np.log10(pct / 100.0 * 9.81)


def _load_event_pga(data_path, event_metadata, event_idx, blacklist=None):

    blacklist_set = None
    if blacklist:
        with open(blacklist) as fh:
            blacklist_set = {ln.strip() for ln in fh
                             if ln.strip() and not ln.strip().startswith('#')}
    ekey = next((c for c in ('event_id', '#EventID', 'KiK_File', 'EVENT')
                 if c in event_metadata.columns), event_metadata.columns[0])
    ev = event_metadata.iloc[event_idx]
    ev_id = str(ev[ekey])
    with h5py.File(data_path, 'r') as f:
        g_data = f['data']
        if ev_id not in g_data or 'pga' not in g_data[ev_id]:
            return None
        g_ev = g_data[ev_id]
        pga_arr = g_ev['pga'][...]
        if blacklist_set and 'stations' in g_ev:
            stations = [s.decode() if isinstance(s, bytes) else s
                        for s in g_ev['stations'][...]]
            keep = np.array([c not in blacklist_set for c in stations],
                            dtype=bool)
            if not keep.all():
                pga_arr = pga_arr[keep]
    return pga_arr


def _densify(xs, ys, per_seg=24):

    xs = np.asarray(xs, float); ys = np.asarray(ys, float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[ok], ys[ok]
    if len(xs) < 2:
        return xs, ys
    dx, dy = [], []
    for i in range(len(xs) - 1):
        s = np.linspace(0, 1, per_seg, endpoint=False)
        dx.append(xs[i] + s * (xs[i + 1] - xs[i]))
        dy.append(ys[i] + s * (ys[i + 1] - ys[i]))
    dx.append(xs[-1:]); dy.append(ys[-1:])
    return np.concatenate(dx), np.concatenate(dy)


def _place_iso_label(iso_x, iso_y, curve_x, curve_y, margin=0.10,
                     avoid=(), label_w=0.34, label_h=0.17):
    """Find the point on an F1 iso-line that sits farthest from the PR curve.
    """
    ix, iy = np.asarray(iso_x, float), np.asarray(iso_y, float)
    room = (ix > margin) & (ix < 1 - margin) & (iy > margin) & (iy < 1 - margin)
    for x0, y0, x1, y1 in avoid:
        room &= ~((ix >= x0) & (ix <= x1) & (iy >= y0) & (iy <= y1))
    if not np.any(room):
        return None
    ix, iy = ix[room], iy[room]
    cx, cy = _densify(curve_x, curve_y)
    if len(cx) == 0:
        return float(ix[len(ix) // 2]), float(iy[len(iy) // 2])
    d = np.min(np.hypot(ix[:, None] - cx[None, :],
                        iy[:, None] - cy[None, :]), axis=1)
    clear = ~np.any(
        (np.abs(ix[:, None] - cx[None, :]) <= label_w / 2) &
        (np.abs(iy[:, None] - cy[None, :]) <= label_h / 2), axis=1)
    pool = np.where(clear)[0]
    j = int(pool[np.argmax(d[pool])]) if len(pool) else int(np.argmax(d))
    return float(ix[j]), float(iy[j])


_CORNERS = [
    ("ll", 0.04, 0.04, "left", "bottom"),
    ("lr", 0.96, 0.04, "right", "bottom"),
    ("ur", 0.96, 0.96, "right", "top"),
    ("ul", 0.04, 0.96, "left", "top"),
]


def _corner_rect(cx, cy, ha, va, w=0.40, h=0.34):
    """Rectangle (x0, y0, x1, y1) a corner-anchored text box will occupy."""
    x0 = cx if ha == "left" else cx - w
    y0 = cy if va == "bottom" else cy - h
    return x0, y0, x0 + w, y0 + h


def _stats_box_rect(xs, ys):
    """Where the stats box will land for this curve, as a rectangle.
    """
    return _corner_rect(*_pick_free_corner(xs, ys))


def _pick_free_corner(xs, ys, w=0.40, h=0.34):
    """Choose the corner whose box overlaps the curve least.

    """
    dx, dy = _densify(xs, ys)
    best, best_hits = _CORNERS[0], None
    for name, cx, cy, ha, va in _CORNERS:
        x0 = cx if ha == "left" else cx - w
        y0 = cy if va == "bottom" else cy - h
        hits = int(np.sum((dx >= x0) & (dx <= x0 + w) &
                          (dy >= y0) & (dy <= y0 + h))) if len(dx) else 0
        if hits == 0:
            return cx, cy, ha, va
        if best_hits is None or hits < best_hits:
            best, best_hits = (name, cx, cy, ha, va), hits
    _, cx, cy, ha, va = best
    return cx, cy, ha, va


def paper_fig4_alt_pr_separated_fulltrace(pred_times_full, pga_exceeded,
                                           pga_labels, alpha, paper_dir, chosen=None,
                                           true_times=None):
    """Full-trace variant of paper_fig4_alt_pr_separated.
    """
    timing = true_times is not None
    conv = "timing required" if timing else "full-trace"
    n_levels = true_times.shape[1] if timing else pga_exceeded.shape[1]
    n_alpha = pred_times_full.shape[2]
    colors = _threshold_colors(n_levels)
    a_arr = np.asarray(alpha) if alpha is not None else np.arange(n_alpha)

    per_level = []
    p_best, r_best, f1_best, aucs, best_a, n_exc_list = [], [], [], [], [], []
    for level in range(n_levels):
        prec, rec, f1s = [], [], []
        for ai in range(n_alpha):
            if timing:
                p, r, f = compute_prec_recall(pred_times_full, true_times, level, ai)
            else:
                p, r, f = compute_classification_prec_recall(pred_times_full, pga_exceeded, level, ai)
            prec.append(p); rec.append(r); f1s.append(f)
        n_exc = int(np.sum(~np.isnan(true_times[:, level]))) if timing \
            else int(np.sum(pga_exceeded[:, level]))
        n_exc_list.append(n_exc)
        if not np.all(np.isnan(f1s)):
            bi = int(np.nanargmax(f1s)) if chosen is None else chosen[level]
            auc = pr_auc(prec, rec)
            f_b = 0.0 if np.isnan(f1s[bi]) and rec[bi] == 0 else f1s[bi]
            p_best.append(prec[bi]); r_best.append(rec[bi])
            f1_best.append(f_b); aucs.append(auc)
            best_a.append(float(a_arr[bi]))
        else:
            p_best.append(np.nan); r_best.append(np.nan)
            f1_best.append(np.nan); aucs.append(np.nan)
            best_a.append(np.nan)
        per_level.append((rec, prec, f1s))

    fig = plt.figure(figsize=(COL2, 5.4), constrained_layout=True)
    gs = fig.add_gridspec(2, n_levels, height_ratios=[1.05, 1.15])
    pr_axes = [fig.add_subplot(gs[0, i]) for i in range(n_levels)]
    axS = fig.add_subplot(gs[1, :])

    iso_R = np.linspace(0.001, 1.0, 400)
    for i, (ax, (rec, prec, f1s)) in enumerate(zip(pr_axes, per_level)):
        for f1_iso in (0.3, 0.5, 0.7):
            with np.errstate(divide="ignore", invalid="ignore"):
                iso_P = f1_iso * iso_R / (2 * iso_R - f1_iso)
            ok = (iso_P >= 0) & (iso_P <= 1.0) & np.isfinite(iso_P)
            ax.plot(iso_R[ok], iso_P[ok], "-", color="lightgray",
                    lw=0.4, alpha=0.85, zorder=0)
            if i == 0:
                spot = _place_iso_label(iso_R[ok], iso_P[ok], rec, prec,
                                        avoid=(_stats_box_rect(rec, prec),),
                                        label_w=0.17, label_h=0.15)
                if spot is not None:
                    ax.text(spot[0], spot[1], f"{f1_iso:.1f}",
                            fontsize=6.0, color="gray",
                            ha="center", va="center", zorder=1,
                            bbox=dict(boxstyle="round,pad=0.12",
                                      fc="white", ec="none", alpha=0.85))

        c = colors[i]
        ax.plot(rec, prec, marker="o", linestyle="-", color=c,
                lw=1.3, ms=3.0,
                markeredgecolor="black", markeredgewidth=0.25, zorder=3)
        a_star = best_a[i]; auc = aucs[i]; n_exc = n_exc_list[i]
        if not np.isnan(a_star):
            bi = int(np.argmin(np.abs(a_arr - a_star)))
            ax.plot(rec[bi], prec[bi], "o", color=c, ms=7,
                    markeredgecolor="black", markeredgewidth=0.9, zorder=6)
            stats = (f"α*={a_star:.2f}\nAUC={auc:.2f}\n"
                     f"n_exc={n_exc}")
        else:
            stats = f"n_exc={n_exc}\n(no F1)"
        _cx, _cy, _ha, _va = _pick_free_corner(rec, prec)
        if not np.isnan(a_star) and np.isnan(prec[bi]):
            dx, dy = _densify(rec, prec)

            def _hits(c, w=0.60, h=0.20):
                x0 = c[1] if c[3] == "left" else c[1] - w
                y0 = c[2] if c[4] == "bottom" else c[2] - h
                return int(np.sum((dx >= x0) & (dx <= x0 + w) &
                                  (dy >= y0) & (dy <= y0 + h)))

            note = min((c for c in _CORNERS if c[4] != _va), key=_hits)
            ax.text(note[1], note[2], "no warnings\nat α*", transform=ax.transAxes,
                    fontsize=5.5, ha=note[3], va=note[4], color="black",
                    style="italic",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white",
                              ec="none", alpha=0.85))
        ax.text(_cx, _cy, stats, transform=ax.transAxes,
                fontsize=5.5, va=_va, ha=_ha, color="black",
                bbox=dict(boxstyle="round,pad=0.2", fc="white",
                          ec="lightgray", lw=0.3, alpha=0.92))

        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
        ax.set_xticks([0.0, 0.5, 1.0])
        if i < n_levels - 1:
            ax.set_xticklabels(["0.0", "0.5", ""])
        ax.set_title(pga_labels[i], fontsize=8.5, fontweight="bold", pad=2)
        ax.grid(True, alpha=0.25, linewidth=0.4)
        ax.tick_params(axis="both", labelsize=8)
        if i == 0:
            ax.set_ylabel("Precision", fontsize=8.5)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Recall", fontsize=8.5)

    pr_axes[0].text(-0.02, 1.25,
                    f"a)  Precision–recall per threshold ({conv})",
                    transform=pr_axes[0].transAxes, fontweight="bold",
                    fontsize=9, va="bottom", ha="left")
    pr_axes[-1].text(1.0, 1.25, "grey arcs: constant F1",
                     transform=pr_axes[-1].transAxes, fontsize=6.5,
                     color="gray", va="bottom", ha="right")

    x = np.arange(n_levels)
    axS.plot(x, p_best, "o-", color=PALETTE[0], lw=1.4, ms=5, label="Precision")
    axS.plot(x, r_best, "s-", color=PALETTE[1], lw=1.4, ms=5, label="Recall")
    axS.plot(x, f1_best, "D-", color=PALETTE[2], lw=1.6, ms=5, label="F1")
    axS.plot(x, aucs, "^--", color="gray", lw=1.0, ms=4, alpha=0.8, label="PR-AUC")
    axS.set_xticks(x)
    axS.set_xticklabels(pga_labels)
    axS.set_xlabel("PGA threshold", fontsize=8.5)
    which = "F1-optimal α" if chosen is None else "validation-selected α*"
    axS.set_ylabel(f"Score (at {which})", fontsize=8.5)
    axS.tick_params(axis="both", labelsize=8)
    axS.set_ylim(0, 1.02)
    axS.grid(True, alpha=0.25, linewidth=0.4)
    axS.legend(fontsize=6.5, framealpha=0.92, edgecolor="gray",
               loc="lower left", handlelength=1.2, borderpad=0.25,
               labelspacing=0.25, handletextpad=0.4, ncol=4)
    axS.text(-0.02, 1.08, f"b)  Scores at {which} ({conv})",
             transform=axS.transAxes, fontweight="bold",
             fontsize=9, va="bottom", ha="left")

    _save_pdf_png(fig, paper_dir, "fig4_alt_pr_separated_timing" if timing
                  else "fig4_alt_pr_separated_fulltrace")


LEADTIME_MIN_N = 15

_LEADTIME_COLS = (("", 5), ("n", 5), ("median", 9), ("≥5 s", 7), ("≥10 s", 6))
_LEADTIME_HEADER = "".join(f"{name:>{w}s}" if name else " " * w
                           for name, w in _LEADTIME_COLS)


def paper_fig5_leadtime(pred_times_full, true_times, pga_labels,
                        best_alphas, paper_dir, at_least=False):
    """Warning lead-time distribution: cumulative curve (a) and spread (b).

    Lead time = (true exceedance time) − (model warning time), keeping only
    records where the warning preceded the shaking. F1-optimal alpha per
    threshold.

    at_least: if True panel a falls, reading "fraction of warnings with at
    least this lead time"; if False it rises, the conventional ECDF. Panel b is
    the same either way.

    Thresholds with fewer than LEADTIME_MIN_N on-time warnings are drawn as
    individual observations rather than summary statistics.
    """
    n_levels = true_times.shape[1]
    colors = _threshold_colors(n_levels)

    fig, (axL, axR) = plt.subplots(
        1, 2, figsize=(COL2, 3.4),
        gridspec_kw={"width_ratios": [1.25, 1]},
        constrained_layout=True,
    )

    min_lead_s = 1e-3
    per_level = []
    for level in range(n_levels):
        ai = best_alphas[level]
        lead = true_times[:, level] - pred_times_full[:, level, ai]
        valid = lead[(lead > min_lead_s) & ~np.isnan(lead)]
        per_level.append(np.sort(valid))

    # ---- panel a: step ECDF -------------------------------------------
    for level, xs in enumerate(per_level):
        c = colors[level]
        lbl = pga_labels[level]
        n = len(xs)
        if n == 0:
            axL.plot([], [], "-", color=c, lw=1.0,
                     label=f"{lbl}   n=0   no on-time warnings")
            continue

        sparse = n < LEADTIME_MIN_N
        if at_least:

            x_plot = np.concatenate([xs, [xs[-1]]])
            y_plot = np.concatenate([(n - np.arange(n)) / n, [0.0]])
            ys_obs = (n - np.arange(n)) / n
        else:

            x_plot = np.concatenate([[xs[0]], xs])
            y_plot = np.concatenate([[0.0], np.arange(1, n + 1) / n])
            ys_obs = np.arange(1, n + 1) / n

        axL.plot(x_plot, y_plot, drawstyle="steps-post", color=c,
                 lw=1.1 if sparse else 1.6,
                 ls="--" if sparse else "-",
                 label=_leadtime_label(lbl, xs, at_least=at_least))

        med = float(np.median(xs))
        if sparse:
            axL.plot(xs, ys_obs, "o", color=c, ms=3.2,
                     markeredgecolor="black", markeredgewidth=0.4, zorder=6)
        else:
            p10, p90 = np.percentile(xs, [10, 90])
            axL.plot(med, 0.5, "o", color=c, ms=5,
                     markeredgecolor="black", markeredgewidth=0.6, zorder=6)
            # p10 is the lead time 90% of warnings beat, so in the survival
            y10, y90 = (0.9, 0.1) if at_least else (0.1, 0.9)
            axL.plot([p10, p90], [y10, y90], "o",
                     markerfacecolor="white", markeredgecolor=c,
                     markeredgewidth=1.3, ms=5, zorder=6)

    ref_y, ref_va = (0.03, "bottom") if at_least else (0.97, "top")
    for ref, lbl in [(1.0, "1 s"), (5.0, "5 s"), (10.0, "10 s")]:
        axL.axvline(ref, color="black", ls="--", lw=0.6, zorder=0)
        axL.text(ref, ref_y, lbl, color="black", fontsize=7.5,
                 ha="center", va=ref_va, zorder=5,
                 transform=axL.get_xaxis_transform(),
                 bbox=dict(facecolor="white", edgecolor="none",
                           pad=1.5, alpha=0.85))
    axL.axhline(0.5, color="gray", ls=":", lw=0.6, alpha=0.6)
    axL.set_xlabel(r"Warning lead time $T_{\mathrm{lead}}$ [s]", fontsize=8.5)
    axL.set_ylabel("Fraction of warnings with at least this lead time"
                   if at_least else
                   "Fraction of warnings with this lead time or less",
                   fontsize=8.5)
    axL.tick_params(axis="both", labelsize=8)
    axL.set_ylim(0, 1.04)
    axL.grid(True, alpha=0.25, linewidth=0.4, which="major")
    from matplotlib.lines import Line2D
    h, lab = axL.get_legend_handles_labels()
    if at_least and h:
        h = [Line2D([], [], color="none")] + h
        lab = [_LEADTIME_HEADER] + lab
    axL.legend(h, lab, framealpha=0.92, edgecolor="gray",
               loc="upper right" if at_least else "lower right",
               prop={"family": "monospace", "size": 6.0},
               handlelength=1.3, borderpad=0.3,
               labelspacing=0.3, handletextpad=0.4)
    axL.text(-0.02, 1.06,
             "a)  Fraction of warnings with at least this lead time"
             if at_least else "a)  Cumulative distribution of lead times",
             transform=axL.transAxes, fontweight="bold",
             fontsize=9, va="bottom", ha="left")

    # ---- panel b: box where n allows, individual warnings where it doesn't --
    dense = [i for i, xs in enumerate(per_level) if len(xs) >= LEADTIME_MIN_N]
    sparse = [i for i, xs in enumerate(per_level)
              if 0 < len(xs) < LEADTIME_MIN_N]

    if dense:
        bp = axR.boxplot([per_level[i] for i in dense],
                         positions=[i + 1 for i in dense],
                         vert=True, widths=0.6, whis=(0, 100),
                         showfliers=False, patch_artist=True,
                         medianprops=dict(color="black", lw=1.2))
        for patch, i in zip(bp["boxes"], dense):
            patch.set_facecolor(colors[i]); patch.set_alpha(0.55)
            patch.set_edgecolor("black"); patch.set_linewidth(0.5)
        for art in bp["whiskers"] + bp["caps"]:
            art.set_color("black"); art.set_linewidth(0.5)

    rng = np.random.default_rng(0)
    for i in sparse:
        xs = per_level[i]
        jitter = rng.uniform(-0.13, 0.13, size=len(xs))
        axR.plot(i + 1 + jitter, xs, "o", color=colors[i], ms=4,
                 markeredgecolor="black", markeredgewidth=0.5,
                 linestyle="None", zorder=5)
        axR.plot([i + 1 - 0.22, i + 1 + 0.22],
                 [np.median(xs)] * 2, "-", color="black", lw=1.2, zorder=6)

    axR.set_xticks(range(1, n_levels + 1))
    axR.set_xticklabels(pga_labels, rotation=30, ha="right")
    axR.set_xlim(0.4, n_levels + 0.6)
    axR.set_ylabel(r"Lead time $T_{\mathrm{lead}}$ [s]", fontsize=8.5)
    axR.set_xlabel("PGA threshold", fontsize=8.5)
    axR.tick_params(axis="both", labelsize=8)
    axR.grid(True, alpha=0.25, linewidth=0.4, axis="y", which="major")
    axR.set_ylim(0, axR.get_ylim()[1] * 1.18)
    y_top = axR.get_ylim()[1]
    for i in range(n_levels):
        n = len(per_level[i])
        italic = "italic" if 0 < n < LEADTIME_MIN_N else "normal"
        axR.text(i + 1, y_top * 0.97, f"n={n}" if n else "n=0",
                 color="black" if n >= LEADTIME_MIN_N else "#666",
                 fontsize=6.5, style=italic, ha="center", va="top")

    if sparse:
        axR.text(-0.02, 1.005,
                 f"box = quartiles  ·  dots = individual warnings "
                 f"(n < {LEADTIME_MIN_N})",
                 transform=axR.transAxes, fontsize=6.5, color="#666",
                 ha="left", va="bottom")

    axR.text(-0.02, 1.06, "b)  Distribution per threshold",
             transform=axR.transAxes, fontweight="bold",
             fontsize=9, va="bottom", ha="left")

    _save_pdf_png(fig, paper_dir,
                  "fig5_leadtime_atleast" if at_least else "fig5_leadtime")


def _leadtime_label(lbl, xs, at_least=False):
    """Legend text for one threshold, using statistics its n can support."""
    n = len(xs)
    med = float(np.median(xs))
    if at_least:
        f5 = float(np.mean(xs >= 5.0))
        f10 = float(np.mean(xs >= 10.0))
        return f"{lbl:<5s}{n:>5d}{med:>7.1f} s{f5:>7.0%}{f10:>6.0%}"
    if n >= LEADTIME_MIN_N:
        p10, p90 = np.percentile(xs, [10, 90])
        return (f"{lbl:<5s} n={n:>4d}  p10/med/p90 "
                f"{p10:.1f}/{med:.1f}/{p90:.1f} s")
    if n >= 3:
        return (f"{lbl:<5s} n={n:>4d}  min/med/max "
                f"{xs[0]:.1f}/{med:.1f}/{xs[-1]:.1f} s")
    return (f"{lbl:<5s} n={n:>4d}  "
            + ", ".join(f"{v:.1f}" for v in xs) + " s")


def _fig6_earliest_p_info(selected, em_reset, wt_info, data_path, ekey):
    """idx -> (earliest-P station distance_km, station index in wt_info).
    Read once from HDF5 p_picks; empty dict if unavailable."""
    info = {}
    if data_path is None or ekey is None:
        return info
    try:
        with h5py.File(data_path, "r") as fh:
            g_data = fh["data"]
            for idx in selected:
                ev = em_reset.iloc[idx]
                ev_id = str(ev[ekey])
                if ev_id not in g_data:
                    continue
                g_ev = g_data[ev_id]
                if "p_picks" not in g_ev:
                    continue
                p_picks = g_ev["p_picks"][...]
                if len(p_picks) == 0:
                    continue
                j = int(np.argmin(p_picks))
                _, _, dist_ev = wt_info[idx]
                dist_ev = np.array(dist_ev)
                if j < len(dist_ev):
                    info[idx] = (float(dist_ev[j]), j)
    except Exception as e:
        print(f"  (earliest-P annotation disabled: {e})")
    return info


def _fig6_legend_handles(only=None):

    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="*", color="gold", lw=0, ms=7,
               markeredgecolor="black", markeredgewidth=0.5,
               label="Earliest-P station"),
        Line2D([], [], marker="o", markerfacecolor="none",
               markeredgecolor="black", markeredgewidth=0.6, lw=0, ms=4,
               label="True exceedance"),
        Line2D([], [], marker=">", color=PALETTE[2], lw=0, ms=5,
               markeredgecolor="black", markeredgewidth=0.3,
               label="On-time warning"),
        Line2D([], [], marker="<", color=PALETTE[1], lw=0, ms=5,
               markeredgecolor="black", markeredgewidth=0.3,
               label="Late warning"),
        Line2D([], [], marker="X", color=PALETTE[3], lw=0, ms=5,
               markeredgecolor="black", markeredgewidth=0.3,
               label="Missed (no warning)"),
        Line2D([], [], marker="x", color="gray", lw=0, ms=4, mew=0.6,
               label="False alarm"),
    ]
    if only is None:
        return handles
    return [h for h in handles if h.get_label() in only]


def _fig68_station_codes(selected, em_reset, wt_info, data_path, ekey):
    """idx -> list of NET.STA station codes aligned with the wt_info dist
    array. Returns {} (per-event missing) if HDF5 is unavailable or the
    stations array length doesn't match (e.g. blacklist filtering applied
    to predictions.pkl but not to the HDF5)."""
    codes = {}
    if data_path is None or ekey is None:
        return codes
    try:
        with h5py.File(data_path, "r") as fh:
            g_data = fh["data"]
            for idx in selected:
                ev = em_reset.iloc[idx]
                ev_id = str(ev[ekey])
                if ev_id not in g_data or "stations" not in g_data[ev_id]:
                    continue
                raw = g_data[ev_id]["stations"][...]
                names = [s.decode() if isinstance(s, bytes) else s
                         for s in raw]
                _, _, dist_ev = wt_info[idx]
                if len(names) == len(np.array(dist_ev)):
                    codes[idx] = names
    except Exception as e:
        print(f"  (station codes unavailable: {e})")
    return codes


def _fig68_draw_panel(ax, idx, level, ai, em_reset, wt_info, earliest_p_info,
                      station_codes, pga_labels, mag_key, max_sta=15):
    """Fig 68 panel: Fig-8-style discrete per-station rows for one event at
    one PGA threshold. Every station that exceeded the threshold, every
    false alarm, and the earliest-P station gets its own row (no overlap
    when stations share a distance), labelled with station code +
    epicentral distance."""
    ev = em_reset.iloc[idx]
    pred, true, dist = wt_info[idx]
    pred = np.array(pred); true = np.array(true); dist = np.array(dist)
    if pred.ndim == 2:
        pred = np.expand_dims(pred, -1)
    true_t = true[:, level]; pred_t = pred[:, level, ai]
    exc = ~np.isnan(true_t); warned = ~np.isnan(pred_t)

    ep_info = earliest_p_info.get(idx)
    if ep_info is not None:
        ep_j = ep_info[1]
    elif len(dist) > 0:
        ep_j = int(np.argmin(dist))
    else:
        ep_j = None
    core = set(np.where(exc)[0].tolist())
    if ep_j is not None:
        core.add(ep_j)
    fa_idx = np.where(warned & ~exc)[0]
    budget = max(0, max_sta - len(core))
    fa_keep = sorted(fa_idx, key=lambda j: dist[j])[:budget]
    show = core | set(fa_keep)
    if not show:
        ax.set_axis_off()
        ax.set_title(f"M{ev[mag_key]:.1f}   (no data)", fontsize=7.8,
                     fontweight="bold", pad=3, loc="center")
        return
    show = sorted(show, key=lambda j: dist[j])[:max_sta]

    codes = station_codes.get(idx)
    ylabels = []
    seen = set()
    for row, j in enumerate(show):
        t_t = true_t[j]; t_p = pred_t[j]
        is_exc = bool(exc[j]); is_warn = bool(warned[j])

        if is_exc and is_warn:
            on_time = t_p < t_t
            seen.add("On-time warning" if on_time else "Late warning")
            seg_c = PALETTE[2] if on_time else PALETTE[1]
            ax.plot([min(t_p, t_t), max(t_p, t_t)], [row, row], "-",
                    color=seg_c, lw=2.4, alpha=0.9,
                    solid_capstyle="round", zorder=2)
            ax.annotate(f"{t_t - t_p:.1f}s", xy=((t_p + t_t) / 2, row),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.5,
                        color=seg_c, zorder=5)
            ax.plot(t_p, row, marker=(">" if on_time else "<"),
                    color=seg_c, ms=7, markeredgecolor="black",
                    markeredgewidth=0.5, zorder=4)
        if is_exc:
            seen.add("True exceedance")
            ax.plot(t_t, row, marker="o", markerfacecolor="none",
                    markeredgecolor="black", markeredgewidth=0.9, ms=6,
                    zorder=3)
        # Missed: exceeded but never warned in time — X on the circle.
        if is_exc and not is_warn:
            seen.add("Missed (no warning)")
            ax.plot(t_t, row, marker="X", color=PALETTE[3], ms=6,
                    markeredgecolor="black", markeredgewidth=0.4,
                    zorder=5)
        if is_warn and not is_exc:
            seen.add("False alarm")
            ax.plot(t_p, row, marker="x", color="gray", ms=5, mew=0.8,
                    alpha=0.5, zorder=2)
        if j == ep_j:
            seen.add("Earliest-P station")
            anchor = [v for v in (t_p, t_t) if not np.isnan(v)]
            stub = min(anchor) if anchor else 2.0
            ax.plot([0, stub], [row, row], color="dimgray", ls=":",
                    lw=0.9, alpha=0.8, zorder=1)
            ax.plot(0, row, marker="*", color="gold",
                    markeredgecolor="black", markeredgewidth=0.6, ms=9,
                    zorder=7)
            if not is_exc and not is_warn:
                ax.annotate(f"no {pga_labels[level]} exceedance",
                            xy=(stub, row), xytext=(3, 0),
                            textcoords="offset points", ha="left",
                            va="center", fontsize=6.8,
                            color="dimgray", zorder=5)

        if codes is not None and j < len(codes):
            ylabels.append(f"{codes[j]}\n{dist[j]:.0f} km")
        else:
            ylabels.append(f"{dist[j]:.0f} km")

    ax.set_yticks(range(len(show)))
    ax.set_yticklabels(ylabels, fontsize=7.2)
    ax.set_ylim(-1.0, len(show) - 0.4)
    ax.invert_yaxis()
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.4)
    ax.tick_params(axis="x", labelsize=8.5)

    n_exc = int(exc.sum())
    n_on = int((exc & warned & (pred_t < true_t)).sum())
    rec_str = f"{n_on / n_exc:.2f}" if n_exc > 0 else "—"
    pill = (f"M{ev[mag_key]:.1f}    n_exc={n_exc}    "
            f"n_ontime={n_on}    recall={rec_str}")
    ax.set_title(pill, fontsize=7.8, fontweight="bold", pad=3, loc="center")
    return seen


def paper_fig68_topmag_multithreshold(wt_info, em_test, pga_labels, alpha,
                                      best_alphas, paper_dir,
                                      mag_key="Magnitude", n_events=2,
                                      levels=None, data_path=None):
    """Fig 68 — alternative of Fig 6 using Fig-8-style discrete per-station
    rows. Each station occupies its own row (so stations at the same
    epicentral distance no longer overlap) and is labelled with its
    NET.STA code and distance. Rows = PGA thresholds, columns =
    top-magnitude events."""
    em_reset = em_test.reset_index(drop=True)
    selected = em_reset.nlargest(n_events, mag_key).index.tolist()
    if not selected:
        print("  Skipped paper Fig 68: no eligible events")
        return

    if levels is None:
        wanted = ["1%g", "2%g", "5%g"]
        levels = [pga_labels.index(w) for w in wanted if w in pga_labels]
    if not levels:
        print("  Skipped paper Fig 68: no matching levels")
        return

    ekey = None
    for cand in ["event_id", "#EventID", "KiK_File", "EVENT"]:
        if cand in em_test.columns:
            ekey = cand; break
    earliest_p_info = _fig6_earliest_p_info(selected, em_reset, wt_info,
                                            data_path, ekey)
    station_codes = _fig68_station_codes(selected, em_reset, wt_info,
                                         data_path, ekey)
    a_arr = np.asarray(alpha) if alpha is not None else None

    n_rows, n_cols = len(levels), len(selected)
    fig, axs = plt.subplots(n_rows, n_cols,
                            figsize=(COL2, 3.0 * n_rows + 0.6),
                            sharex=True, constrained_layout=True,
                            squeeze=False)

    seen_all = set()
    for r, level in enumerate(levels):
        ai = best_alphas[level]
        a_star = float(a_arr[ai]) if a_arr is not None else None
        for c, idx in enumerate(selected):
            drawn = _fig68_draw_panel(axs[r][c], idx, level, ai, em_reset,
                                      wt_info, earliest_p_info, station_codes,
                                      pga_labels, mag_key)
            if drawn:
                seen_all |= drawn
        row_lbl = (f"{pga_labels[level]}"
                   + (f"   α*={a_star:.2f}" if a_star is not None else ""))
        axs[r][0].set_ylabel(row_lbl, fontsize=8.8, fontweight="bold")

    fig.supxlabel("Time after first P-arrival [s]", fontsize=9.5)
    axs[0][-1].legend(handles=_fig6_legend_handles(only=seen_all),
                      fontsize=7.6, framealpha=0.92, edgecolor="gray",
                      loc="upper right", handlelength=1.4, borderpad=0.35,
                      labelspacing=0.3, handletextpad=0.5)
    fig.suptitle("Warning timeline per station: top-magnitude events "
                 "across thresholds", fontsize=10, fontweight="bold")

    _save_pdf_png(fig, paper_dir, "fig68_warning_timeline_topmag")


# ── Waveform warning timeline ────────────────────────────────────────────────

def _gmm_quantile(w, mu, sig, q, n_grid=500):
    """Quantile of a Gaussian mixture via fine-grid CDF interpolation."""
    from scipy.stats import norm as sp_norm
    lo = float(np.min(mu) - 4 * np.max(sig))
    hi = float(np.max(mu) + 4 * np.max(sig))
    xs = np.linspace(lo, hi, n_grid)
    cdf_v = np.sum(w[:, None] * sp_norm.cdf(
        (xs[None, :] - mu[:, None]) / sig[:, None]), axis=0)
    idx = int(np.searchsorted(cdf_v, q, side="left"))
    idx = max(1, min(idx, n_grid - 1))
    t = (q - cdf_v[idx - 1]) / (cdf_v[idx] - cdf_v[idx - 1] + 1e-12)
    return float(xs[idx - 1] + t * (xs[idx] - xs[idx - 1]))


def _load_event_waveforms(data_path, ev_id, blacklist_set=None):
    """Return (waveforms, p_picks, station_names) for one event, blacklist-filtered
    so that indices align row-for-row with wt_info."""
    with h5py.File(data_path, "r") as f:
        g = f["data"][ev_id]
        wav = g["waveforms"][...]          # (n_sta, 3000, 3)
        picks = g["p_picks"][...]          # (n_sta,)
        names = [s.decode() if isinstance(s, bytes) else s
                 for s in g["stations"][...]]
    if blacklist_set:
        keep = [i for i, s in enumerate(names) if s not in blacklist_set]
        wav = wav[keep]; picks = picks[keep]
        names = [names[i] for i in keep]
    return wav, picks, names


PGA_FLOOR_LOG = float(np.log10(0.001 * 9.81))
PGA_CEIL_LOG = float(np.log10(3.0 * 9.81))


def _warning_times_from_raw(raw_ev, times, log_thr, alpha_val, n_sta):
    """First cutout at which P(PGA >= thr) >= alpha, per station.

    `raw_ev` is indexed [time_index][station] -> (K, 3) mixture parameters.
    Recomputing here rather than reusing wt_info keeps the warning marker on
    the same grid as the plotted quantile curve, so the two coincide.
    """
    from scipy.stats import norm as sp_norm
    out = np.full(n_sta, np.nan)
    for lt_i, lt in enumerate(times):
        raw = np.asarray(raw_ev[lt_i])
        for j in range(min(n_sta, len(raw))):
            if np.isfinite(out[j]):
                continue
            w, mu, sig = raw[j][:, 0], raw[j][:, 1], raw[j][:, 2]
            w = w / (w.sum() + 1e-12)
            prob = float(np.sum(w * (1 - sp_norm.cdf((log_thr - mu) / sig))))
            if prob >= alpha_val:
                out[j] = lt
    return out


def paper_fig_waveform_warning(wt_info, em_test, pga_labels, alpha, best_alphas,
                                raw_preds, lead_times, paper_dir,
                                mag_key="Magnitude", n_events=2, level=0,
                                data_path=None, blacklist=None, n_stations=4,
                                dense_preds=None):
    """Waveform-based warning timeline.

    Rows are stations sorted by epicentral distance, columns are the
    top-magnitude events. Each panel draws the East-component waveform, the
    running observed PGA, the predicted (1-alpha*) quantile, the threshold, the
    model warning time, the true exceedance time and the lead-time interval.

    `dense_preds` is the pkl written by dense_preds_waveform_fig.py, holding
    mixture parameters on the 0.2 s grid. Without it the curve falls back to
    the seven sparse cutouts in predictions.pkl, which quantises the warning
    times.
    """
    if data_path is None or raw_preds is None or lead_times is None:
        print("  Skipped waveform warning figure: need data_path and raw_preds")
        return

    SR = 100.0
    TIME_BEFORE = 5.0
    earliest_p_samp = int(TIME_BEFORE * SR)          # 500
    t_ax = (np.arange(3000) - earliest_p_samp) / SR  # -5 … +25 s

    em_reset = em_test.reset_index(drop=True)
    selected = em_reset.nlargest(n_events, mag_key).index.tolist()
    ekey = next((c for c in ("event_id", "#EventID", "KiK_File", "EVENT")
                 if c in em_test.columns), None)

    blacklist_set = None
    if blacklist:
        with open(blacklist) as fh:
            blacklist_set = {ln.strip() for ln in fh
                             if ln.strip() and not ln.strip().startswith("#")}

    dense_times, dense_map = None, {}
    if dense_preds:
        with open(dense_preds, "rb") as fh:
            _d = pickle.load(fh)
        dense_times = np.asarray(_d["times"])
        dense_map = _d["preds"]
        print(f"  Dense grid: {len(dense_times)} cutouts for "
              f"{len(dense_map)} events ({dense_preds})")

    ai = best_alphas[level]
    alpha_val = float(np.asarray(alpha)[ai])
    log_thr = _label_to_log_thr(pga_labels[level])
    q_lo = round(1.0 - alpha_val, 6)   # e.g. 0.10 for alpha=0.90
    q_hi = round(alpha_val, 6)          # e.g. 0.90

    # ── Load per-event waveforms and select station rows ─────────────────
    evdata = []
    for idx in selected:
        ev = em_reset.iloc[idx]
        ev_id = str(ev[ekey])
        pred, true, dist = wt_info[idx]
        true_t = np.array(true)[:, level]
        dist_arr = np.array(dist)

        if ev_id in dense_map:
            times_ev = dense_times
            raw_ev = dense_map[ev_id]
        else:
            times_ev = np.asarray(lead_times)
            raw_ev = [np.asarray(raw_preds[k][idx])
                      for k in range(len(lead_times))]

        pred_t = _warning_times_from_raw(raw_ev, times_ev, log_thr,
                                         alpha_val, len(dist_arr))

        try:
            wav, picks, names = _load_event_waveforms(
                data_path, ev_id, blacklist_set)
        except Exception as e:
            print(f"  Cannot load waveforms for {ev_id}: {e}")
            evdata.append(None); continue

        exc = ~np.isnan(true_t); warned = ~np.isnan(pred_t)
        ep_j = int(np.argmin(dist_arr))
        core = set(np.where(exc)[0].tolist()) | {ep_j}
        budget = max(0, n_stations - len(core))
        fa_keep = sorted(np.where(warned & ~exc)[0],
                         key=lambda j: dist_arr[j])[:budget]
        show = sorted(core | set(fa_keep),
                      key=lambda j: dist_arr[j])[:n_stations]
        evdata.append(dict(idx=idx, ev=ev, pred_t=pred_t, true_t=true_t,
                           dist=dist_arr, wav=wav, picks=picks,
                           names=names, show=show,
                           times_ev=times_ev, raw_ev=raw_ev,
                           dense=ev_id in dense_map))

    n_rows = max((len(d["show"]) for d in evdata if d), default=1)
    n_cols = len(selected)
    fig, axs = plt.subplots(n_rows, n_cols,
                             figsize=(COL2, 2.0 * n_rows + 0.7),
                             constrained_layout=True, squeeze=False)

    ax_wav_legend = None   # twin axis of top-right panel — legend drawn here so it renders above waveform

    for c, d in enumerate(evdata):
        if d is None:
            for r in range(n_rows): axs[r][c].set_axis_off()
            continue
        idx = d["idx"]; ev = d["ev"]
        pred_t = d["pred_t"]; true_t = d["true_t"]
        dist_arr = d["dist"]; wav_all = d["wav"]
        picks_all = d["picks"]; names = d["names"]; show = d["show"]
        times_ev = d["times_ev"]; raw_ev = d["raw_ev"]; is_dense = d["dense"]

        for r, j in enumerate(show):
            ax = axs[r][c]
            if j >= len(wav_all):
                ax.set_axis_off(); continue

            wav = wav_all[j]                              # (3000, 3)
            horiz = np.sqrt(wav[:, 0]**2 + wav[:, 1]**2)
            running = np.maximum.accumulate(horiz)
            eps = 1e-12
            log_running = np.log10(np.maximum(running, eps))

            p_samp_j = int(picks_all[j]) if j < len(picks_all) else earliest_p_samp
            p_time_j = (p_samp_j - earliest_p_samp) / SR

            signed_wav = wav[:, 0]
            ax_wav = ax.twinx()
            pre  = t_ax < p_time_j
            post = ~pre
            peak = np.abs(signed_wav).max() or 1.0
            ax_wav.plot(t_ax[pre],  signed_wav[pre],
                        color="#cccccc", lw=0.35, zorder=1)
            ax_wav.plot(t_ax[post], signed_wav[post],
                        color="#7aaed4", lw=0.5, zorder=1)
            f = ((np.log10(0.2 * 9.81) - PGA_FLOOR_LOG)
                 / (PGA_CEIL_LOG - PGA_FLOOR_LOG))
            half = peak * 2.0
            ax_wav.set_ylim(-half * f / (1.0 - f), half)
            ax_wav.set_yticks([]); ax_wav.set_yticklabels([])
            for sp in ax_wav.spines.values():
                sp.set_visible(False)
            if r == 0 and c == n_cols - 1:
                ax_wav_legend = ax_wav

            ax.plot(t_ax, log_running, color="black", lw=0.9, zorder=2)

            # warning fires exactly when it crosses the threshold.
            step_t, step_q = [], []
            for lt_i, lt in enumerate(times_ev):
                raw = np.asarray(raw_ev[lt_i])
                if j >= len(raw): continue
                params = raw[j]                           # (K, 3)
                w = params[:, 0]; mu = params[:, 1]; sig = params[:, 2]
                w = w / (w.sum() + 1e-12)
                step_t.append(lt)
                step_q.append(_gmm_quantile(w, mu, sig, q_lo))

            if step_t:
                t_s = np.array(step_t)
                q_s = np.array(step_q)
                ax.step(t_s, q_s, where="post", color="royalblue",
                        lw=1.4, zorder=5)
                if not is_dense:
                    ax.plot(t_s, q_s, ls="none", marker="o", ms=1.8,
                            color="royalblue", zorder=6)

            ax.axhline(log_thr, color="firebrick", ls="--", lw=0.9,
                       alpha=0.85, zorder=3)

            # Negative lead (warning at or after the exceedance) gets no span
            pt = pred_t[j]; tt = true_t[j]
            if np.isfinite(pt) and np.isfinite(tt):
                lead = tt - pt
                if lead > 0:
                    ax.axvspan(pt, tt, alpha=0.10, color="green", zorder=2)
                ax.text(0.5 * (pt + tt) if lead > 0 else pt, 0.90,
                        f"{lead:.1f}s",
                        color="seagreen" if lead > 0 else "#d55e00",
                        fontsize=5.6, ha="center", va="top", zorder=8,
                        transform=ax.get_xaxis_transform(),
                        bbox=dict(facecolor="white", edgecolor="none",
                                  pad=0.8, alpha=0.75))

            # Warning (blue) and exceedance (red) vertical markers.  Red is
            # drawn first and blue on top, so a warning is never hidden.  When
            # the two coincide (a warning issued exactly at the exceedance,
            if np.isfinite(tt):
                ax.axvline(tt, color="firebrick", lw=1.1, zorder=6)
            if np.isfinite(pt):
                ln = ax.axvline(pt, color="royalblue", lw=1.1, zorder=7)
                if np.isfinite(tt) and abs(pt - tt) < 0.3:
                    ln.set_dashes((3, 2))

            g_vals = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05,
                               0.1, 0.2, 0.5, 1.0])
            tick_log = np.log10(g_vals * 9.81)
            labels = [f"{g:.0f}g" if g >= 1 else f"{g*100:g}%g" for g in g_vals]
            ax.set_yticks(tick_log)
            ax.set_yticklabels(labels, fontsize=5.8)
            ax.set_ylim(PGA_FLOOR_LOG, PGA_CEIL_LOG)
            ax.set_xlim(-1, 26)
            ax.tick_params(axis="x", labelsize=7.0)
            ax.grid(True, axis="x", alpha=0.2, linewidth=0.4)
            ax.yaxis.grid(True, alpha=0.25, linewidth=0.35, ls=":")

            sta_lbl = names[j] if j < len(names) else f"sta{j}"
            ax.set_ylabel(f"{sta_lbl}\n{dist_arr[j]:.0f} km", fontsize=6.2)

        axs[0][c].set_title(f"M{ev[mag_key]:.1f}", fontsize=9,
                             fontweight="bold", pad=4)
        for r in range(len(show), n_rows):
            axs[r][c].set_axis_off()

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    legend_elements = [
        Line2D([0], [0], color="#cccccc", lw=0.9,
               label="Pre-P noise (arbitrary scale)"),
        Line2D([0], [0], color="#7aaed4", lw=0.9,
               label="Post-P waveform (arbitrary scale)"),
        Line2D([0], [0], color="black",     lw=0.9, label="Observed PGA (running max)"),
        Line2D([0], [0], color="royalblue", lw=1.4,
               label=f"Predicted PGA ({q_lo:.0%} quantile)"),
        Line2D([0], [0], color="royalblue", lw=1.1, label="Warning time"),
        Line2D([0], [0], color="firebrick", lw=1.1, label="True exceedance"),
        Line2D([0], [0], color="firebrick", lw=0.9, ls="--",
               label=f"Threshold ({pga_labels[level]})"),
    ]
    legend_host = ax_wav_legend if ax_wav_legend is not None else axs[0][-1]
    legend_host.legend(handles=legend_elements, fontsize=4.5,
                       framealpha=0.70, edgecolor="gray",
                       loc="upper right", handlelength=1.0, borderpad=0.2,
                       labelspacing=0.18, handletextpad=0.3)

    fig.supxlabel("Time after first P-arrival [s]", fontsize=9.5)
    fig.suptitle(
        f"Waveform warning timeline — {pga_labels[level]} "
        f"(α*={alpha_val:.2f}): top-magnitude events",
        fontsize=10, fontweight="bold")

    stem = f"fig_waveform_warning_{pga_labels[level].replace('%g', 'pct_g')}"
    _save_pdf_png(fig, paper_dir, stem)


_PAPER_EVENT_NAMES = {
    "75757": "Iquique mainshock",
}


def _fmt_prob(p, a, nd=2):
    """Probability label that never contradicts the warn / no-warn styling.
    """
    q = 10 ** nd
    r = round(p * q) / q
    if p >= a and r < a:
        r = np.ceil(p * q) / q
    elif p < a and r >= a:
        r = np.floor(p * q) / q
        if r >= a:
            r -= 1 / q
    return f"{r:.{nd}f}"


def paper_fig_event_pdf_row(
        raw_preds, lead_times, wt_info, em_test, pga_labels, alpha,
        best_alphas, data_path, paper_dir,
        event_idx,
        threshold_indices=(0, 1, 2),
        cutout_seconds=(4, 8, 16, 25),
        mag_key="Magnitude", blacklist=None,
        event_label=None, layout="row"):
    """MDN PDFs per station and cutout for one event.
    """
    if raw_preds is None or lead_times is None:
        print("  Skipped paper event-PDF-row: no raw MDN params in pkl")
        return
    if event_idx is None:
        print("  Skipped paper event-PDF-row: no event_idx supplied")
        return

    em_reset = em_test.reset_index(drop=True)
    ev = em_reset.iloc[event_idx]
    pred, true, dist = wt_info[event_idx]
    dist = np.array(dist)
    n_sta = len(dist)
    if n_sta == 0:
        print(f"  Skipped paper event-PDF-row (idx {event_idx}): no stations")
        return

    lt_arr = np.array(lead_times)
    cutout_indices, seen = [], set()
    for tsec in cutout_seconds:
        i = int(np.argmin(np.abs(lt_arr - tsec)))
        if i not in seen:
            cutout_indices.append(i); seen.add(i)

    order = np.argsort(dist)

    true_pga = _load_event_pga(data_path, em_reset, event_idx, blacklist)
    if true_pga is not None and true_pga.ndim == 2:
        true_pga = np.nanmax(true_pga, axis=1)

    ekey = next((c for c in ("event_id", "#EventID", "KiK_File", "EVENT")
                 if c in em_test.columns), em_test.columns[0])
    sta_names = [f"sta_{j}" for j in range(n_sta)]
    try:
        with h5py.File(data_path, "r") as fh:
            ev_id = str(ev[ekey])
            if ev_id in fh["data"] and "stations" in fh["data"][ev_id]:
                sta_names = [s.decode() if isinstance(s, bytes) else s
                             for s in fh["data"][ev_id]["stations"][()]]
    except Exception:
        pass

    bounds = np.array([0.01, 0.02, 0.05, 0.1, 0.2])
    bounds_log = np.log10(bounds * 9.81)
    x_lo = bounds_log[0] - 0.7
    x_hi = float(np.log10(0.5 * 9.81) + 0.12)
    pga_x = np.linspace(x_lo, x_hi, 400)

    palette = list(_threshold_colors(n_sta))
    sta_colors = [None] * n_sta
    for k, si in enumerate(order):
        sta_colors[si] = palette[k]

    thr_logs = [_label_to_log_thr(pga_labels[lvl]) for lvl in threshold_indices]
    thr_alphas = [float(alpha[best_alphas[lvl]]) for lvl in threshold_indices]
    thr_labels = [pga_labels[lvl] for lvl in threshold_indices]

    ncols = len(cutout_indices)
    if layout not in ("row", "col", "grid"):
        raise ValueError(f"unknown layout {layout!r}; use row, col or grid")
    if layout == "grid":
        n_gr = int(np.ceil(ncols / 2))
        fig, axs2 = plt.subplots(
            n_gr, 2,
            figsize=(8.2, (0.40 * n_sta + 0.75) * n_gr + 1.05),
            sharex=True, sharey=True,
            constrained_layout=True,
        )
        axs2 = np.atleast_2d(axs2)
        axs = axs2.ravel()
        label_axes = list(axs2[:, 0])
        for spare in axs[ncols:]:          # odd cutout counts leave a gap
            spare.set_axis_off()
    elif layout == "col":
        fig, axs = plt.subplots(
            ncols, 1,
            figsize=(6.5, (0.32 * n_sta + 0.55) * ncols + 0.9),
            sharex=True, sharey=True,
            constrained_layout=True,
        )
        axs = np.atleast_1d(axs)
        label_axes = list(axs)             # every panel is leftmost
    else:
        fig, axs = plt.subplots(
            1, ncols,
            figsize=(9.0, 0.46 * n_sta + 1.5),
            sharex=True, sharey=True,
            constrained_layout=True,
        )
        axs = np.atleast_1d(axs)
        label_axes = [axs[0]]

    strip_fill_frac = 0.85
    thr_styles = [("#b9b9b9", 0.5, (0, (1.5, 2.0))),
                  ("#9a9a9a", 0.6, (0, (3.0, 2.0))),
                  ("#767676", 0.7, (0, (5.0, 2.0)))]

    for ci, lt_idx in enumerate(cutout_indices):
        ax = axs[ci]
        raw = np.array(raw_preds[lt_idx][event_idx])

        for ti, lg in enumerate(thr_logs):
            col, lw, dsh = thr_styles[ti % len(thr_styles)]
            ax.axvline(lg, color=col, lw=lw, ls=dsh, alpha=0.9, zorder=2)

        for k, si in enumerate(order):
            pga_pred = raw[si]
            w = pga_pred[:, 0]
            mu = pga_pred[:, 1]
            sig = np.clip(pga_pred[:, 2], 1e-4, None)
            comp = w * sp_norm.pdf(pga_x.reshape(-1, 1), loc=mu, scale=sig)
            pdf = comp.sum(axis=-1)
            peak = pdf.max() if pdf.max() > 0 else 1.0

            y_baseline = float((n_sta - 1) - k)
            y_curve = y_baseline + (pdf / peak) * strip_fill_frac

            probs, warned_flags = [], []
            for lg, av in zip(thr_logs, thr_alphas):
                p = float(np.sum(w * (1 - sp_norm.cdf((lg - mu) / sig))))
                probs.append(p); warned_flags.append(p >= av)
            any_warn = any(warned_flags)

            if k % 2 == 1:
                ax.axhspan(y_baseline, y_baseline + 1.0,
                           color="black", alpha=0.025, zorder=0)
            ax.hlines(y_baseline, x_lo, x_hi, colors="lightgray",
                      lw=0.4, alpha=0.6, zorder=1)
            ax.fill_between(pga_x, y_baseline, y_curve,
                            color=sta_colors[si],
                            alpha=0.30 if any_warn else 0.12,
                            linewidth=0, zorder=3)
            comp_top = y_baseline + 0.95
            for cmp_i in range(comp.shape[-1]):
                y_comp = y_baseline + (comp[:, cmp_i] / peak) * strip_fill_frac
                ax.plot(pga_x, np.minimum(y_comp, comp_top),
                        color=sta_colors[si], lw=0.45,
                        alpha=0.45 if any_warn else 0.3, zorder=3)
            ax.plot(pga_x, y_curve, color=sta_colors[si],
                    lw=1.0, alpha=1.0 if any_warn else 0.75, zorder=5)

            if (true_pga is not None and si < len(true_pga)
                    and np.isfinite(true_pga[si])):
                pk = float(true_pga[si])
                if pk <= x_hi:
                    ax.vlines(pk, y_baseline, y_baseline + strip_fill_frac,
                              colors="#555555", lw=0.6, alpha=0.9, zorder=6)
                    ax.plot(pk, y_baseline + strip_fill_frac,
                            marker="v", ms=3.4, mfc="#222222", mec="white",
                            mew=0.4, ls="none", zorder=7)
                else:
                    ax.plot(x_hi - 0.015 * (x_hi - x_lo),
                            y_baseline + 0.45 * strip_fill_frac,
                            marker=">", ms=3.4, mfc="#222222", mec="white",
                            mew=0.4, ls="none", zorder=7)

            for ti, (lg, p, wf, av) in enumerate(
                    zip(thr_logs, probs, warned_flags, thr_alphas)):
                ax.text(lg, y_baseline + 0.90, _fmt_prob(p, av),
                        fontsize=6.2, ha="center", va="top",
                        color=sta_colors[si] if wf else "#7d7d7d",
                        fontweight="bold" if wf else "normal",
                        bbox=dict(boxstyle="round,pad=0.06", fc="white",
                                  ec="none", alpha=0.85),
                        zorder=7)

        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(-0.05, n_sta)
        tick_keep = [0.01, 0.02, 0.05, 0.2, 0.5]
        tick_keep = [b for b in tick_keep
                     if x_lo <= np.log10(b * 9.81) <= x_hi]
        ax.set_xticks(np.log10(np.array(tick_keep) * 9.81))
        ax.set_xticklabels([f"{b * 100:g}%g" for b in tick_keep],
                           fontsize=8.2)
        ax.set_title(f"t = {lt_arr[lt_idx]:g} s", fontsize=9.5)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)

    yt, ytl = [], []
    for k, si in enumerate(order):
        y_baseline = float((n_sta - 1) - k)
        pk = ""
        if (true_pga is not None and si < len(true_pga)
                and np.isfinite(true_pga[si])):
            pctg = (10 ** true_pga[si] / 9.81) * 100
            pk = f", {pctg:.1f}%g" if pctg < 10 else f", {pctg:.0f}%g"
        yt.append(y_baseline + 0.40)
        ytl.append(f"{sta_names[si] if si < len(sta_names) else f'sta_{si}'}\n"
                   f"{dist[si]:.0f} km{pk}")
    for _ax in label_axes:
        _ax.set_yticks(yt)
        _ax.set_yticklabels(ytl, fontsize=7.2)

    # marginal warnings live).
    alpha_txt = ", ".join(f"{a:.2f}" for a in thr_alphas)
    from matplotlib.lines import Line2D
    fig.legend(
        handles=[
            Line2D([0], [0], color="#555555", lw=0.6, marker="v", ms=3.4,
                   mfc="#222222", mec="white", mew=0.4,
                   label="Recorded peak PGA"),
            Line2D([0], [0], color="none", marker=">", ms=3.4,
                   mfc="#222222", mec="white", mew=0.4,
                   label="peak beyond axis"),
            Line2D([0], [0], color="#9a9a9a", ls=(0, (3.0, 2.0)), lw=0.6,
                   label="PGA thresholds (1, 2, 5%g)"),
            Line2D([0], [0], color="none",
                   label=f"bold = warning issued  ($\\alpha^*$ = {alpha_txt})"),
        ],
        fontsize=7.2, loc="lower center", ncol=4, frameon=False,
        handlelength=1.8, columnspacing=1.8)
    fig.set_layout_engine("constrained", rect=(0.0, 0.055, 1.0, 0.945))

    event_name = event_label or _PAPER_EVENT_NAMES.get(str(ev[ekey]))
    subject = (f"{event_name} M{ev[mag_key]:.1f}" if event_name
               else f"event {ev[ekey]} (M{ev[mag_key]:.1f})")
    fig.suptitle(
        f"Predicted PGA distributions per station — {subject}",
        fontsize=11.5, fontweight="bold")

    kind = layout
    if event_name:
        name_slug = event_name.lower().replace(" ", "-").replace("/", "-")
        stem = f"fig_event_pdf_{kind}_M{ev[mag_key]:.1f}_{name_slug}"
    else:
        stem = f"fig_event_pdf_{kind}_M{ev[mag_key]:.1f}_evid{ev[ekey]}"
    _save_pdf_png(fig, paper_dir, stem)
    return event_idx


def make_paper_plots(output_dir, pred_times_full, true_times, mag, pga_labels,
                     alpha, wt_info, em_test, best_alphas, raw_preds,
                     lead_times, thresholds, data_path, mag_key,
                     lead_time_indices, pga_levels,
                     forced_event_idx=None, blacklist=None,
                     dense_preds=None, cls_alphas=None):
    paper_dir = os.path.join(output_dir, "paper")
    os.makedirs(paper_dir, exist_ok=True)

    pga_exceeded_paper = None
    if data_path is not None and thresholds is not None:
        try:
            full_pga = load_full_trace_pga(data_path, em_test, blacklist)
            if len(full_pga) == true_times.shape[0]:
                lbl_to_g = {f"{round(t*100)}%g": float(t) for t in thresholds}
                thr_g = np.array([lbl_to_g[l] for l in pga_labels if l in lbl_to_g])
                if len(thr_g) == true_times.shape[1]:
                    log_thr = np.log10(thr_g * 9.81)
                    pga_exceeded_paper = full_pga[:, None] >= log_thr[None, :]
        except Exception as e:
            print(f"  WARN: could not build full-trace pga_exceeded for paper plots: {e}")

    print(f"\n=== PAPER PLOTS → {paper_dir} ===")
    with plt.rc_context(PAPER_RC):
        if pga_exceeded_paper is not None:
            paper_fig4_alt_pr_separated_fulltrace(pred_times_full,
                                                   pga_exceeded_paper,
                                                   pga_labels, alpha, paper_dir,
                                                   chosen=cls_alphas)
        print("• Fig 4 (supplement)  PR per threshold, timing required")
        paper_fig4_alt_pr_separated_fulltrace(
            pred_times_full, None, pga_labels, alpha, paper_dir,
            chosen=best_alphas if cls_alphas is not None else None,
            true_times=true_times)
        print("• Fig 5  Lead-time cumulative curve + spread (both directions)")
        for _at_least in (True,):
            paper_fig5_leadtime(pred_times_full, true_times, pga_labels,
                                best_alphas, paper_dir, at_least=_at_least)
        print("• Fig 68  Warning timeline per station (top-mag, stacked)")
        paper_fig68_topmag_multithreshold(
            wt_info, em_test, pga_labels, alpha,
            best_alphas, paper_dir, mag_key=mag_key,
            n_events=2, data_path=data_path,
        )
        print("• Fig waveform  Waveform warning timeline (reviewer alternative)")
        paper_fig_waveform_warning(
            wt_info, em_test, pga_labels, alpha, best_alphas,
            raw_preds, lead_times, paper_dir,
            mag_key=mag_key, n_events=2, level=0,
            data_path=data_path, blacklist=blacklist,
            dense_preds=dense_preds,
        )
        for lvl in pga_levels:
            for lt_idx in lead_time_indices:
                t_s = lead_times[lt_idx] if lead_times is not None else lt_idx

        if forced_event_idx is not None:
            print("• Fig event-PDF-grid  cutouts in a 2-column grid "
                  "(forced event)")
            paper_fig_event_pdf_row(
                raw_preds, lead_times, wt_info, em_test, pga_labels,
                alpha, best_alphas, data_path, paper_dir,
                event_idx=forced_event_idx,
                mag_key=mag_key, blacklist=blacklist, layout="grid",
            )
    print(f"\nPaper plots saved to: {paper_dir}/")


if __name__ == '__main__':
    main()
