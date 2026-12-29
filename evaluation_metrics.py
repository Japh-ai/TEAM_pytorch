# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
"""Warning-time and threshold-exceedance metrics."""
import argparse
import pickle
import os
import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import norm as sp_norm

import sys
sys.path.insert(0, os.path.dirname(__file__))
from src.data_loading import loader


def load_predictions(path):
    with open(path, 'rb') as f:
        full = pickle.load(f)
    if len(full) == 6:
        times, _, _, raw_preds, wt_info, alpha = full
    else:
        wt_info = full
        alpha = None
        times = None
        raw_preds = None
    return wt_info, alpha, times, raw_preds


def load_event_metadata_test(data_path, split_method='test_2016'):
    em = pd.read_hdf(data_path, 'metadata/event_metadata')
    mask = loader.TrainDevTestSplitter.run_method(em, split_method, False, (False, False, True))
    return em[mask]


def extract_arrays_full(wt_info, event_metadata, mag_key):
    """Concatenate per-event warning time info, keeping all alpha levels."""
    pred_list, true_list, dist_list, mag_list = [], [], [], []
    for (pred, true, dist), (_, ev) in zip(wt_info, event_metadata.iterrows()):
        pred = np.array(pred)
        true = np.array(true)
        dist = np.array(dist)
        if pred.ndim == 2:
            pred = np.expand_dims(pred, axis=-1)
        pred_list.append(pred)
        true_list.append(true)
        dist_list.append(dist)
        mag_list.append(np.ones_like(dist) * ev[mag_key])
    return (np.concatenate(pred_list),   # (N, n_thresholds, n_alpha)
            np.concatenate(true_list),   # (N, n_thresholds)
            np.concatenate(dist_list),   # (N,)
            np.concatenate(mag_list))    # (N,)


def compute_prec_recall(pred_times_full, true_times, level, alpha_idx,
                        min_warning_time=0):
    """Compute precision and recall at a given PGA level and alpha index.
    Exact logic from generate_plots.py."""
    pred_times = pred_times_full[:, :, alpha_idx]

    diff = true_times - pred_times
    late_warnings = diff <= min_warning_time
    diff[late_warnings] = np.nan

    true_warnings = ~np.isnan(diff)
    all_warnings = np.logical_and(~np.isnan(pred_times), ~late_warnings)
    exceedances = ~np.isnan(true_times)

    n_tw = np.sum(true_warnings[:, level])
    n_aw = np.sum(all_warnings[:, level])
    n_ex = np.sum(exceedances[:, level])

    p = n_tw / n_aw if n_aw > 0 else np.nan
    r = n_tw / n_ex if n_ex > 0 else np.nan
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else np.nan
    return p, r, f1


def alphas_from_csv(path, alpha, pga_labels, rule="per_threshold"):
    df = pd.read_csv(path)
    df = df[df["rule"] == rule]
    grid = np.asarray(alpha, dtype=float)
    out = []
    for conv in ("lead_time", "full_trace"):
        chosen = df[df["convention"] == conv].set_index("threshold")["alpha"]
        idx = []
        for lbl in pga_labels:
            hit = np.flatnonzero(np.isclose(grid, chosen[lbl]))
            if len(hit) != 1:
                raise ValueError(f"{path}: {conv} alpha {chosen[lbl]} at {lbl} "
                                 f"is not on the alpha grid {list(grid)}")
            idx.append(int(hit[0]))
        out.append(idx)
    return out[0], out[1]


def pr_auc(prec, rec):
    """Area under the precision-recall curve for one threshold, by trapezoid.

    Undefined-precision points are dropped and recall ties broken by precision.
    Sorting on recall alone leaves tie order to NumPy, which changed between
    versions and shifted the reported AUC.
    """
    p_in = np.asarray(list(prec), dtype=float)
    r_in = np.asarray(list(rec), dtype=float)
    if not np.any(~np.isnan(p_in) & ~np.isnan(r_in)):
        return float('nan')

    p = np.append(p_in, [1, 0])
    r = np.append(r_in, [0, 1])
    keep = ~np.isnan(p) & ~np.isnan(r)
    p, r = p[keep], r[keep]
    order = np.lexsort((p, r))
    p, r = p[order], r[order]
    return float(np.sum((p[1:] + p[:-1]) * (r[1:] - r[:-1]) / 2))


def load_full_trace_pga(data_path, event_metadata, blacklist=None):
    """Full-trace pga per event, blacklist-masked so it aligns row-for-row with
    true_times from extract_arrays_full."""
    blacklist_set = None
    if blacklist:
        with open(blacklist) as fh:
            blacklist_set = {ln.strip() for ln in fh
                             if ln.strip() and not ln.strip().startswith('#')}

    event_key = 'event_id'
    for cand in ['KiK_File', '#EventID', 'EVENT', 'event_id']:
        if cand in event_metadata.columns:
            event_key = cand
            break

    pga_list = []
    with h5py.File(data_path, 'r') as f:
        g_data = f['data']
        for _, ev in event_metadata.iterrows():
            ev_id = str(ev[event_key])
            if ev_id not in g_data:
                continue
            g_ev = g_data[ev_id]
            if 'pga' not in g_ev:
                continue
            pga_arr = g_ev['pga'][...]
            if blacklist_set and 'stations' in g_ev:
                stations = [s.decode() if isinstance(s, bytes) else s
                            for s in g_ev['stations'][...]]
                keep = np.array([c not in blacklist_set for c in stations], dtype=bool)
                if not keep.all():
                    pga_arr = pga_arr[keep]
            pga_list.append(pga_arr)
    return np.concatenate(pga_list) if pga_list else np.array([])


def compute_classification_prec_recall(pred_times_full, pga_exceeded,
                                       level, alpha_idx):
    """Precision/recall against full-trace pga, regardless of when the peak
    arrived: a warning at any cutout counts."""
    pred_yes = ~np.isnan(pred_times_full[:, level, alpha_idx])
    true_yes = pga_exceeded[:, level]
    tp = int(np.sum(pred_yes & true_yes))
    fp = int(np.sum(pred_yes & ~true_yes))
    fn = int(np.sum(~pred_yes & true_yes))
    p = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    r = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else np.nan
    return p, r, f1


def plot_event_timeline(wt_info, event_metadata, pga_labels, alpha, output_dir,
                        best_alphas, event_indices=None, level=0, mag_key='Magnitude',
                        n_events=3):
    """For selected events, show a horizontal bar chart: each station is a row
    (sorted by distance), bars show true exceedance time and predicted warning time."""
    em_reset = event_metadata.reset_index(drop=True)
    if event_indices is None:
        top = em_reset.nlargest(n_events * 3, mag_key)
        event_indices = []
        for idx in top.index:
            _, t, _ = wt_info[idx]
            if np.sum(~np.isnan(np.array(t)[:, level])) >= 10:
                event_indices.append(idx)
            if len(event_indices) == n_events:
                break

    ai = best_alphas[level]

    for idx in event_indices:
        ev = em_reset.iloc[idx]
        pred, true, dist = wt_info[idx]
        pred = np.array(pred); true = np.array(true); dist = np.array(dist)
        if pred.ndim == 2:
            pred = np.expand_dims(pred, axis=-1)

        exc_mask = ~np.isnan(true[:, level])
        if np.sum(exc_mask) < 3:
            continue

        true_exc = true[exc_mask, level]
        pred_exc = pred[exc_mask, level, ai]
        dist_exc = dist[exc_mask]

        order = np.argsort(dist_exc)
        true_exc = true_exc[order]
        pred_exc = pred_exc[order]
        dist_exc = dist_exc[order]

        n_sta = len(dist_exc)
        max_sta = min(n_sta, 40)  # cap for readability
        true_exc = true_exc[:max_sta]
        pred_exc = pred_exc[:max_sta]
        dist_exc = dist_exc[:max_sta]

        fig, ax = plt.subplots(figsize=(8, max(4, max_sta * 0.25)))
        y = np.arange(max_sta)
        ylabels = [f'{d:.0f} km' for d in dist_exc]

        ax.barh(y, true_exc, height=0.4, color='C3', alpha=0.6)

        for i in range(max_sta):
            if np.isnan(pred_exc[i]):
                ax.plot(true_exc[i] * 0.5, y[i] + 0.25, 'x', c='black', ms=6,
                        mew=1.5, zorder=5)
            elif pred_exc[i] < true_exc[i]:
                ax.barh(y[i] + 0.25, pred_exc[i], height=0.3, color='C2', alpha=0.8)
            else:
                ax.barh(y[i] + 0.25, pred_exc[i], height=0.3, color='C1', alpha=0.8)

        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        handles = [
            Patch(facecolor='C3', alpha=0.6, label='True exceedance'),
            Patch(facecolor='C2', alpha=0.8, label='Pred (on-time)'),
            Patch(facecolor='C1', alpha=0.8, label='Pred (late)'),
            Line2D([], [], marker='x', color='black', linestyle='None',
                   ms=6, mew=1.5, label='No warning'),
        ]
        ax.set_yticks(y)
        ax.set_yticklabels(ylabels, fontsize=7)
        ax.set_xlabel('Time after origin [s]')
        ax.set_ylabel('Station (by distance)')
        ax.set_title(f'M{ev[mag_key]:.1f} {ev.get("EventLocationName", "")[:30]} — '
                     f'{pga_labels[level]}, α={alpha[ai]:.2f}',
                     fontsize=11)
        ax.legend(handles=handles, fontsize=8, loc='lower right')
        ax.grid(True, alpha=0.2, axis='x')
        ax.invert_yaxis()

        suffix = pga_labels[level].replace('%', 'pct')
        out = os.path.join(output_dir,
                           f'event_timeline_M{ev[mag_key]:.1f}_idx{idx}_{suffix}.png')
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved → {out}')


def plot_station_probability_distributions(raw_preds, times, wt_info, event_metadata,
                                           pga_labels, thresholds, alpha, output_dir,
                                           best_alphas, data_path, level=0, n_events=3,
                                           n_stations=6, lead_time_idx=2, mag_key='Magnitude'):
    """For selected events, show the MDN probability density at each station"""
    if raw_preds is None or times is None:
        print('  Skipped (no raw predictions in pkl)')
        return

    em_reset = event_metadata.reset_index(drop=True)

    if '#EventID' in em_reset.columns:
        event_key = '#EventID'
    elif 'KiK_File' in em_reset.columns:
        event_key = 'KiK_File'
    else:
        event_key = em_reset.columns[0]
    top = em_reset.nlargest(n_events * 3, mag_key)
    selected = []
    for idx in top.index:
        _, t, _ = wt_info[idx]
        t = np.array(t)
        if np.sum(~np.isnan(t[:, level])) >= 1:
            selected.append(idx)
        if len(selected) == n_events:
            break

    ai = best_alphas[level]
    alpha_val = alpha[ai]
    log_threshold = np.log10(thresholds[level] * 9.81)

    bounds = np.array([0.01, 0.02, 0.05, 0.1, 0.2])
    bounds_log = np.log10(bounds * 9.81)
    x_lo = bounds_log[0] - 0.8   # some padding left of 1%g
    x_hi = bounds_log[-1] + 0.8  # some padding right of 20%g
    pga_x = np.linspace(x_lo, x_hi, 500)

    h5f = h5py.File(data_path, 'r')

    for idx in selected:
        ev = em_reset.iloc[idx]
        _, true, dist = wt_info[idx]
        true = np.array(true); dist = np.array(dist)

        ev_id = str(ev[event_key])
        if ev_id in h5f['data'] and 'stations' in h5f['data'][ev_id]:
            sta_names = [s.decode() if isinstance(s, bytes) else s
                         for s in h5f['data'][ev_id]['stations'][()]]
        else:
            sta_names = [f'sta_{j}' for j in range(len(dist))]

        if lead_time_idx >= len(raw_preds):
            lead_time_idx = len(raw_preds) - 1
        raw = np.array(raw_preds[lead_time_idx][idx])

        exc_mask = ~np.isnan(true[:, level])
        exc_indices = np.where(exc_mask)[0]
        order = np.argsort(dist[exc_indices])
        sta_indices = exc_indices[order[:n_stations]]

        if len(sta_indices) < 1:
            print(f'  Skipped event idx={idx} — no stations exceeded threshold')
            continue

        n_sta = len(sta_indices)
        ridge_spacing = 1.6
        fig, ax = plt.subplots(figsize=(7, ridge_spacing * n_sta + 1.2))
        ax.set_frame_on(True)

        colors = plt.cm.viridis(np.linspace(0.2, 0.8, n_sta))

        for i, si in enumerate(sta_indices):
            pga_pred_sta = raw[si]  # (n_thresholds, 3)
            weights = pga_pred_sta[:, 0]
            mus = pga_pred_sta[:, 1]
            sigmas = np.clip(pga_pred_sta[:, 2], 1e-4, None)

            exc_prob = np.sum(
                weights * (1 - sp_norm.cdf(
                    (log_threshold - mus) / sigmas
                ))
            )

            pdf = np.sum(
                weights * sp_norm.pdf(pga_x.reshape(-1, 1), loc=mus, scale=sigmas),
                axis=-1
            )
            if np.max(pdf) > 0:
                pdf = pdf / np.max(pdf)

            y_offset = ridge_spacing * i
            c = colors[i]

            ax.plot(pga_x, pdf + y_offset, c=c, lw=1.5)
            ax.fill_between(pga_x, y_offset, pdf + y_offset,
                            where=(pga_x > log_threshold),
                            color=c, alpha=0.4)

            for w_j, mu_j, s_j in zip(weights, mus, sigmas):
                if s_j < 0.01 and w_j > 0.05:
                    marker_h = 0.4 * w_j / np.max(weights)
                    ax.plot([mu_j, mu_j], [y_offset, y_offset + marker_h],
                            c=c, lw=1.5, alpha=0.6)
                    ax.plot(mu_j, y_offset + marker_h, '|', c=c, ms=4, mew=1.5)

            bold = 'bold' if exc_prob > alpha_val else 'normal'
            sta_label = sta_names[si] if si < len(sta_names) else f'sta_{si}'
            ax.text(x_lo - 0.05, y_offset + 0.5,
                    f'{sta_label}\n{dist[si]:.0f} km', fontsize=8, color=c,
                    va='center', ha='right', weight=bold)
            ax.text(x_hi + 0.05, y_offset + 0.5,
                    f'p={exc_prob:.2f}', fontsize=10, color=c, ha='left',
                    va='center', weight=bold)

        ax.axvline(log_threshold, color='grey', ls='--', lw=1, alpha=0.7)

        ax.set_xticks(bounds_log)
        ax.set_xticklabels([f'{x * 100:.0f}%g' for x in bounds],
                           fontsize=10, rotation=0)
        for tick_label in ax.get_xticklabels():
            if tick_label.get_text() == pga_labels[level]:
                tick_label.set_weight('bold')
                tick_label.set_fontsize(12)

        ax.set_yticks([])
        ax.set_xlim(x_lo, x_hi)
        ax.set_title(f'M{ev[mag_key]:.1f} {ev.get("EventLocationName", "")[:25]} — '
                     f't={times[lead_time_idx]:.1f}s, threshold={pga_labels[level]}, '
                     f'α={alpha_val:.2f}',
                     fontsize=11)

        suffix = pga_labels[level].replace('%', 'pct')
        out = os.path.join(output_dir,
                           f'station_pdfs_M{ev[mag_key]:.1f}_idx{idx}_{suffix}.png')
        fig.savefig(out, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved → {out}')

    h5f.close()


def write_summary(pred_times_full, true_times, dists, mag, pga_labels, alpha,
                  wt_info, event_metadata, output_dir, label, best_alphas,
                  raw_preds=None, lead_times=None, thresholds=None, data_path=None,
                  mag_key='Magnitude', blacklist=None, cls_alphas=None,
                  alphas_from=None):
    """Write a comprehensive results_summary.txt with tables and event examples."""
    em_reset = event_metadata.reset_index(drop=True)
    lines = []
    w = lines.append

    w("=" * 70)
    w(f"  TEAM_pytorch Results Summary — {label}")
    w("=" * 70)
    w("")

    n_levels = true_times.shape[1]
    n_alpha = pred_times_full.shape[2]

    pga_exceeded = None
    if data_path is not None and thresholds is not None:
        try:
            full_pga = load_full_trace_pga(data_path, event_metadata, blacklist)
            if len(full_pga) != true_times.shape[0]:
                print(f"WARN: full-trace pga rows ({len(full_pga)}) != true_times rows "
                      f"({true_times.shape[0]}); skipping classification table")
            else:
                lbl_to_g = {f"{round(t*100)}%g": float(t) for t in thresholds}
                thr_g = np.array([lbl_to_g[l] for l in pga_labels if l in lbl_to_g])
                if len(thr_g) == n_levels:
                    log_thr = np.log10(thr_g * 9.81)
                    pga_exceeded = full_pga[:, None] >= log_thr[None, :]
                else:
                    print(f"WARN: could not align thresholds to pga_labels; "
                          f"skipping classification table")
        except Exception as e:
            print(f"WARN: could not load full-trace pga ({e}); "
                  f"skipping classification table")

    if alphas_from:
        w("1. OVERALL METRICS (at the alpha chosen on the validation set)")
        w("-" * 70)
        w("")
        w(f"  Alpha per threshold and view from {alphas_from}.")
        w("")
    else:
        w("1. OVERALL METRICS (at F1-optimal alpha per threshold)")
        w("-" * 70)
        w("")
        w("  Two views over the same thresholds, each at its own F1-optimal alpha.")
        w("")

    w("  1A. LEAD-TIME SCORING")
    w("  " + "-" * 66)
    w("  Truth: station-record with a threshold crossing time.")
    w("  TP:    warning issued strictly before the crossing time.")
    w("")
    w(f"  {'Threshold':>10}  {'AUC':>6}  {'α value':>8}  {'Prec':>6}  {'Rec':>6}"
      f"  {'F1':>6}  {'#Exceed':>8}  {'#Total':>8}")
    w(f"  {'-'*68}")

    for level in range(n_levels):
        ai = best_alphas[level]
        pred_t = pred_times_full[:, level, ai]
        true_t = true_times[:, level]
        diff = true_t - pred_t
        late = diff <= 0
        diff_c = diff.copy(); diff_c[late] = np.nan
        tw = ~np.isnan(diff_c)
        aw = np.logical_and(~np.isnan(pred_t), ~late)
        ex = ~np.isnan(true_t)
        n_tw = np.sum(tw); n_aw = np.sum(aw); n_ex = np.sum(ex)
        p = n_tw / n_aw if n_aw > 0 else float('nan')
        r = n_tw / n_ex if n_ex > 0 else float('nan')
        f1 = 2*p*r/(p+r) if (p+r) > 0 else float('nan')

        prec_l, rec_l = [], []
        for a_i in range(n_alpha):
            pp, rr, _ = compute_prec_recall(pred_times_full, true_times, level, a_i)
            prec_l.append(pp); rec_l.append(rr)
        auc = pr_auc(prec_l, rec_l)

        w(f"  {pga_labels[level]:>10}  {auc:>6.3f}  {alpha[ai]:>8.2f}  "
          f"{p:>6.3f}  {r:>6.3f}  {f1:>6.3f}  {n_ex:>8}  {len(true_t):>8}")

    w("")

    if pga_exceeded is not None:
        w("  1B. FULL-TRACE CLASSIFICATION (no in-window restriction)")
        w("  " + "-" * 66)
        w("  Truth: full-trace pga >= log10(thr * 9.81), any arrival time.")
        w("  TP:    warning issued at any cutout for a record that exceeded.")
        w("")
        w(f"  {'Threshold':>10}  {'AUC':>6}  {'α value':>8}  {'Prec':>6}  {'Rec':>6}"
          f"  {'F1':>6}  {'#Exceed':>8}  {'#Total':>8}")
        w(f"  {'-'*68}")

        for level in range(n_levels):
            f1s_cls = []
            prec_cls, rec_cls = [], []
            for a_i in range(n_alpha):
                pp, rr, ff = compute_classification_prec_recall(
                    pred_times_full, pga_exceeded, level, a_i)
                prec_cls.append(pp); rec_cls.append(rr); f1s_cls.append(ff)
            if np.all(np.isnan(f1s_cls)):
                w(f"  {pga_labels[level]:>10}    n/a       n/a     n/a     n/a"
                  f"     n/a  {int(pga_exceeded[:, level].sum()):>8}"
                  f"  {pga_exceeded.shape[0]:>8}")
                continue
            ai = cls_alphas[level] if cls_alphas is not None else int(np.nanargmax(f1s_cls))
            p_b, r_b, f1_b = prec_cls[ai], rec_cls[ai], f1s_cls[ai]

            auc = pr_auc(prec_cls, rec_cls)

            n_ex_cls = int(pga_exceeded[:, level].sum())
            w(f"  {pga_labels[level]:>10}  {auc:>6.3f}  {alpha[ai]:>8.2f}  "
              f"{p_b:>6.3f}  {r_b:>6.3f}  {f1_b:>6.3f}  {n_ex_cls:>8}  "
              f"{pga_exceeded.shape[0]:>8}")
        w("")

    w("2. COLUMN DEFINITIONS")
    w("-" * 70)
    w("")
    w("  Threshold  PGA level as a percentage of g (9.81 m/s^2).")
    w("  Alpha (α)  decision level: warn when P(exceedance) >= alpha.")
    w(f"             Values scanned: {alpha}")
    w("  AUC        area under the precision-recall curve over all alpha.")
    w("  Prec       true_warnings / all_warnings_issued.")
    w("  Rec        true_warnings / actual_exceedances.")
    w("  F1         2*P*R / (P+R).")
    w("  #Exceed    station-records that exceeded the threshold.")
    w("  #Total     station-records in the test set.")
    w("")

    w("3. WARNING LEAD-TIME STATISTICS (seconds before actual exceedance)")
    w("-" * 70)
    w(f"  {'Threshold':>10}  {'Median':>8}  {'Mean':>8}  {'Std':>8}  "
      f"{'Min':>8}  {'Max':>8}  {'n_valid':>8}")
    w(f"  {'-'*60}")

    for level in range(n_levels):
        ai = best_alphas[level]
        pred_t = pred_times_full[:, level, ai]
        true_t = true_times[:, level]
        lead = true_t - pred_t
        valid = lead[lead > 0]
        if len(valid) == 0:
            w(f"  {pga_labels[level]:>10}  {'--':>8}  {'--':>8}  {'--':>8}  "
              f"{'--':>8}  {'--':>8}  {0:>8}")
        else:
            w(f"  {pga_labels[level]:>10}  {np.median(valid):>8.2f}  {np.mean(valid):>8.2f}  "
              f"{np.std(valid):>8.2f}  {np.min(valid):>8.2f}  {np.max(valid):>8.2f}  "
              f"{len(valid):>8}")
    w("")
    w("  Lead time = crossing time - warning time. Late warnings excluded.")
    w("")

    w("4. PERFORMANCE BY MAGNITUDE (1%g threshold)")
    w("-" * 70)
    mag_bins = [(2.0, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 4.5), (4.5, 5.0), (5.0, 7.0)]
    level = 0
    ai = best_alphas[level]
    w(f"  {'Mag bin':>10}  {'#Events':>8}  {'#Exceed':>8}  {'Prec':>6}  "
      f"{'Rec':>6}  {'F1':>6}")
    w(f"  {'-'*55}")

    for lo, hi in mag_bins:
        mask = (mag >= lo) & (mag < hi)
        if np.sum(mask) == 0:
            continue
        p_sub = pred_times_full[mask, level, ai]
        t_sub = true_times[mask, level]
        diff = t_sub - p_sub
        late = diff <= 0
        diff_c = diff.copy(); diff_c[late] = np.nan
        tw = ~np.isnan(diff_c)
        aw = np.logical_and(~np.isnan(p_sub), ~late)
        ex = ~np.isnan(t_sub)
        n_tw = np.sum(tw); n_aw = np.sum(aw); n_ex = np.sum(ex)
        p = n_tw / n_aw if n_aw > 0 else float('nan')
        r = n_tw / n_ex if n_ex > 0 else float('nan')
        f1 = 2*p*r/(p+r) if (p+r) > 0 else float('nan')
        m_ev = em_reset[(em_reset[mag_key] >= lo) & (em_reset[mag_key] < hi)]
        w(f"  {f'M{lo}-{hi}':>10}  {len(m_ev):>8}  {n_ex:>8}  "
          f"{p:>6.3f}  {r:>6.3f}  {f1:>6.3f}")

    w("")

    w("5. EXAMPLE EVENTS (station-level detail)")
    w("-" * 70)

    examples = []
    top = em_reset.nlargest(10, mag_key)
    for idx in top.index:
        _, t, _ = wt_info[idx]
        if np.sum(~np.isnan(np.array(t)[:, 0])) >= 10:
            examples.append(idx)
        if len(examples) == 3:
            break

    for idx in examples:
        ev = em_reset.iloc[idx]
        pred, true, dist_ev = wt_info[idx]
        pred = np.array(pred); true = np.array(true); dist_ev = np.array(dist_ev)
        if pred.ndim == 2:
            pred = np.expand_dims(pred, axis=-1)

        w(f"  Event idx={idx}: M{ev[mag_key]:.1f}, "
          f"{ev.get('EventLocationName', ev.get('event_id', 'Unknown'))}")
        time_val = ev.get('Time', ev.get('origin_time', 'N/A'))
        lat_val = ev.get('Latitude', ev.get('latitude', '?'))
        lon_val = ev.get('Longitude', ev.get('longitude', '?'))
        depth_val = ev.get('Depth/Km', ev.get('depth_km', '?'))
        w(f"    Time: {time_val}")
        w(f"    Location: ({lat_val}, {lon_val}), "
          f"Depth: {depth_val} km")
        w(f"    Stations: {len(dist_ev)}, Distance range: "
          f"{dist_ev.min():.1f}-{dist_ev.max():.1f} km")

        for level in range(n_levels):
            ai_l = best_alphas[level]
            true_t = true[:, level]
            pred_t = pred[:, level, ai_l]
            exc = ~np.isnan(true_t)
            warned_ontime = exc & ~np.isnan(pred_t) & (pred_t < true_t)
            warned_late = exc & ~np.isnan(pred_t) & (pred_t >= true_t)
            missed = exc & np.isnan(pred_t)
            fa = ~exc & ~np.isnan(pred_t)
            w(f"    {pga_labels[level]:>5}: {np.sum(exc):>3} exceed, "
              f"{np.sum(warned_ontime):>3} on-time, "
              f"{np.sum(warned_late):>3} late, "
              f"{np.sum(missed):>3} missed, "
              f"{np.sum(fa):>3} false-alarm")

        w(f"    --- Closest 10 stations (1%g, α={alpha[best_alphas[0]]:.2f}) ---")
        order = np.argsort(dist_ev)[:10]
        w(f"    {'Dist':>8}  {'TrueTime':>9}  {'PredTime':>9}  {'LeadTime':>9}  {'Status':>10}")
        for si in order:
            d = dist_ev[si]
            tt = true[si, 0]
            pt = pred[si, 0, best_alphas[0]]
            if np.isnan(tt):
                status = 'no-exceed'
                lt_str = '--'
            elif np.isnan(pt):
                status = 'MISSED'
                lt_str = '--'
            elif pt < tt:
                status = 'ON-TIME'
                lt_str = f'{tt - pt:.2f}s'
            else:
                status = 'LATE'
                lt_str = f'{tt - pt:.2f}s'
            tt_str = f'{tt:.2f}' if not np.isnan(tt) else '--'
            pt_str = f'{pt:.2f}' if not np.isnan(pt) else '--'
            w(f"    {d:>7.1f}km  {tt_str:>9}  {pt_str:>9}  {lt_str:>9}  {status:>10}")
        w("")

    w("6. MDN COMPONENT WIDTHS")
    w("-" * 70)
    w("")

    if raw_preds is not None and lead_times is not None:
        sigma_threshold = 0.01  # below this = "collapsed"

        w(f"  6a. Collapsed component statistics (sigma < {sigma_threshold})")
        w(f"  {'Lead time':>10}  {'% collapsed':>12}  {'Mean sigma':>11}  "
          f"{'Median sigma':>13}  {'n_components':>13}")
        w(f"  {'-'*65}")

        for lt_i, lt in enumerate(lead_times):
            all_sigmas = []
            for ev_i in range(len(raw_preds[lt_i])):
                raw = np.array(raw_preds[lt_i][ev_i])
                sigs = np.clip(raw[:, :, 2].flatten(), 1e-4, None)
                all_sigmas.extend(sigs.tolist())
            all_sigmas = np.array(all_sigmas)
            n_collapsed = np.sum(all_sigmas < sigma_threshold)
            pct = 100 * n_collapsed / len(all_sigmas)
            w(f"  {lt:>9.1f}s  {pct:>11.1f}%  {np.mean(all_sigmas):>11.4f}  "
              f"{np.median(all_sigmas):>13.4f}  {len(all_sigmas):>13}")
        w("")

        n_pdf_events = 3
        n_pdf_stations = 6
        pdf_lead_time_idx = 2  # t=2.0s (same as plot_station_probability_distributions)
        pdf_level = 0  # 1%g (default level)

        try:
            h5f_sum = h5py.File(data_path, 'r')
            if '#EventID' in em_reset.columns:
                ev_key = '#EventID'
            elif 'KiK_File' in em_reset.columns:
                ev_key = 'KiK_File'
            else:
                ev_key = em_reset.columns[0]
            has_h5 = True
        except Exception:
            has_h5 = False

        top_ev = em_reset.nlargest(n_pdf_events * 3, mag_key)
        pdf_selected = []
        for idx_ev in top_ev.index:
            _, t_ev, _ = wt_info[idx_ev]
            t_ev = np.array(t_ev)
            if np.sum(~np.isnan(t_ev[:, pdf_level])) >= n_pdf_stations:
                pdf_selected.append(idx_ev)
            if len(pdf_selected) == n_pdf_events:
                break

        lt_idx = min(pdf_lead_time_idx, len(lead_times) - 1)
        log_t = np.log10(thresholds[pdf_level] * 9.81) if thresholds is not None else None
        from scipy.stats import norm as sp_norm_local

        w(f"  6b. MDN components for stations shown in the per-event PDF plots")
        w(f"      (same events, same stations, lead time t={lead_times[lt_idx]:.1f}s, "
          f"threshold={pga_labels[pdf_level]})")
        w("  " + "-" * 65)

        for idx_ev in pdf_selected:
            ev = em_reset.iloc[idx_ev]
            _, true_ev, dist_ev = wt_info[idx_ev]
            true_ev = np.array(true_ev); dist_ev = np.array(dist_ev)
            raw_ev = np.array(raw_preds[lt_idx][idx_ev])

            exc_mask = ~np.isnan(true_ev[:, pdf_level])
            exc_indices = np.where(exc_mask)[0]
            order = np.argsort(dist_ev[exc_indices])
            sta_indices = exc_indices[order[:n_pdf_stations]]

            if has_h5:
                ev_id = str(ev[ev_key])
                if ev_id in h5f_sum['data'] and 'stations' in h5f_sum['data'][ev_id]:
                    sta_names = [s.decode() if isinstance(s, bytes) else s
                                 for s in h5f_sum['data'][ev_id]['stations'][()]]
                else:
                    sta_names = [f'sta_{j}' for j in range(len(dist_ev))]
            else:
                sta_names = [f'sta_{j}' for j in range(len(dist_ev))]

            w("")
            w(f"  Event idx={idx_ev}: M{ev[mag_key]:.1f} "
              f"{ev.get('EventLocationName', ev.get('event_id', 'Unknown'))}")
            w("")

            for si in sta_indices:
                r = raw_ev[si]
                sigs = np.clip(r[:, 2], 1e-4, None)
                n_coll = int(np.sum(sigs < sigma_threshold))
                sta_name = sta_names[si] if si < len(sta_names) else f'sta_{si}'

                if log_t is not None:
                    p_exc = np.sum(r[:, 0] * (1 - sp_norm_local.cdf(
                        (log_t - r[:, 1]) / sigs)))
                else:
                    p_exc = float('nan')

                tag = f" *** {n_coll}/5 collapsed" if n_coll >= 3 else ""
                w(f"    {sta_name} ({dist_ev[si]:.0f} km) — p={p_exc:.2f}{tag}")
                w(f"      {'Comp':>4}  {'Weight':>7}  {'Mu':>7}  {'Sigma':>9}  "
                  f"{'PGA(g)':>8}")  # Mu is log10(m/s²), PGA = 10^Mu / 9.81
                for j in range(r.shape[0]):
                    wt = r[j, 0]
                    mu = r[j, 1]
                    sig = max(r[j, 2], 1e-4)
                    pga_g = 10**mu / 9.81
                    flag = " [C]" if sig < sigma_threshold else ""
                    w(f"      {j:>4}  {wt:>7.3f}  {mu:>7.3f}  {sig:>9.4f}  "
                      f"{pga_g*100:>7.1f}%g{flag}")
                w("")

        if has_h5:
            h5f_sum.close()

    else:
        w("  (Skipped: no raw predictions available in this pkl file)")

    w("")

    w("7. FULL PER-ALPHA BREAKDOWN")
    w("-" * 70)
    w(f"  {'Threshold':>10}  {'Alpha':>6}  {'Prec':>6}  {'Rec':>6}  {'F1':>6}  "
      f"{'TrueWarn':>8}  {'AllWarn':>8}  {'Exceed':>8}")
    w(f"  {'-'*72}")

    csv_rows = []
    for level in range(n_levels):
        for ai in range(n_alpha):
            p_ai, r_ai, f1_ai = compute_prec_recall(pred_times_full, true_times, level, ai)
            pred_t = pred_times_full[:, level, ai]
            true_t = true_times[:, level]
            diff = true_t - pred_t
            late = diff <= 0
            diff_c = diff.copy(); diff_c[late] = np.nan
            n_tw = int(np.sum(~np.isnan(diff_c)))
            n_aw = int(np.sum(np.logical_and(~np.isnan(pred_t), ~late)))
            n_ex = int(np.sum(~np.isnan(true_t)))
            best_marker = " *" if ai == best_alphas[level] else ""
            w(f"  {pga_labels[level]:>10}  {alpha[ai]:>6.2f}  {p_ai:>6.3f}  "
              f"{r_ai:>6.3f}  {f1_ai:>6.3f}  {n_tw:>8}  {n_aw:>8}  {n_ex:>8}{best_marker}")
            csv_rows.append({
                'threshold': pga_labels[level],
                'threshold_g': thresholds[level] if thresholds is not None else '',
                'alpha': alpha[ai],
                'precision': round(p_ai, 4) if not np.isnan(p_ai) else '',
                'recall': round(r_ai, 4) if not np.isnan(r_ai) else '',
                'f1': round(f1_ai, 4) if not np.isnan(f1_ai) else '',
                'true_warnings': n_tw,
                'all_warnings': n_aw,
                'exceedances': n_ex,
                'total': len(true_t),
                'best_alpha': ai == best_alphas[level],
            })
        w("")  # blank line between thresholds

    w("  (* = F1-optimal alpha for that threshold)")
    w("")

    csv_path = os.path.join(output_dir, 'results_all_alphas.csv')
    df_csv = pd.DataFrame(csv_rows)
    df_csv.to_csv(csv_path, index=False)
    print(f'Saved → {csv_path}')

    csv_best_path = os.path.join(output_dir, 'results_best.csv')
    df_best = df_csv[df_csv['best_alpha']].drop(columns=['best_alpha'])
    auc_list, lead_median, lead_mean = [], [], []
    for level in range(n_levels):
        prec_l, rec_l = [], []
        for a_i in range(n_alpha):
            pp, rr, _ = compute_prec_recall(pred_times_full, true_times, level, a_i)
            prec_l.append(pp); rec_l.append(rr)
        auc = pr_auc(prec_l, rec_l)
        auc_list.append(round(auc, 4))
        ai = best_alphas[level]
        pred_t = pred_times_full[:, level, ai]
        true_t = true_times[:, level]
        lead = true_t - pred_t
        valid = lead[lead > 0]
        lead_median.append(round(float(np.median(valid)), 2) if len(valid) > 0 else '')
        lead_mean.append(round(float(np.mean(valid)), 2) if len(valid) > 0 else '')
    df_best = df_best.copy()
    df_best['auc'] = auc_list
    df_best['lead_time_median_s'] = lead_median
    df_best['lead_time_mean_s'] = lead_mean
    df_best.to_csv(csv_best_path, index=False)
    print(f'Saved → {csv_best_path}')

    out = os.path.join(output_dir, 'results_summary.txt')
    with open(out, 'w') as f:
        f.write('\n'.join(lines))
    print(f'Saved → {out}')


def main():
    parser = argparse.ArgumentParser(description='Warning-time and threshold-exceedance metrics')
    parser.add_argument('--predictions_path', type=str, required=True,
                        help='Path to predictions.pkl from evaluate_strict.py')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to HDF5 dataset')
    parser.add_argument('--mag_key', type=str, default='Magnitude',
                        help='Magnitude column name in event_metadata')
    parser.add_argument('--split', type=str, default='test_2016',
                        help='Test split method for event_metadata')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory (default: <predictions_dir>/metrics/)')
    parser.add_argument('--label', type=str, default='TEAM_pytorch',
                        help='Label for the model in plots')
    parser.add_argument('--pga_level', type=str, default='1',
                        help="""PGA threshold(s) in %%g for per-event plots.
                             Comma-separated or "all". Examples: --pga_level
                             1 --pga_level 1,5,10 --pga_level all""")
    parser.add_argument('--n_events', type=int, default=3,
                        help='Number of events for fig8 timelines and fig9 PDFs (default: 3)')
    parser.add_argument('--lead_time', type=str, default=None,
                        help="""Lead time in seconds for fig9 PDFs (default:
                             2.0s). Use "all" to sweep every evaluation
                             time. Otherwise must match one of the
                             evaluation times (0.5, 1, 2, 4, 8, 16, 25)""")
    parser.add_argument('--blacklist', type=str, default=None,
                        help="""Path to station blacklist file. Required for
                             the full-trace classification table (1B) to
                             align row-for-row with predictions.pkl. Should
                             match what evaluate_strict.py used (e.g.
                             configs/blacklist_chile.txt).""")
    parser.add_argument('--alphas_from', type=str, default=None,
                        help="""alpha_validation.csv from alpha_validation.py.
                             Score and plot at the alpha chosen on the
                             validation set (rule per_threshold) instead of
                             the F1-optimal alpha on this set: the lead-time
                             alpha for tables and figures, the full-trace
                             alpha for the full-trace table (1B).""")
    parser.add_argument('--paper_figures', action='store_true',
                        help="""Also generate the publication figures into a
                             paper/ subfolder (see paper_figures.py).""")
    parser.add_argument('--paper_event_id', type=str, default=None,
                        help="""Event id to feature in the per-event paper
                             figures. If unset, the largest-magnitude event
                             with enough in-window exceedances is chosen
                             automatically.""")
    parser.add_argument('--dense_preds', type=str, default=None,
                        help="""pkl from dense_preds_waveform_fig.py holding
                             MDN parameters on the dense 0.2 s grid.
                             Required for the waveform figure to use the
                             same warning times as the other figures.""")
    args = parser.parse_args()

    base_dir = args.output_dir or os.path.dirname(args.predictions_path)
    output_dir = os.path.join(base_dir, 'metrics')
    os.makedirs(output_dir, exist_ok=True)

    print(f'Loading predictions: {args.predictions_path}')
    wt_info, alpha, lead_times, raw_preds = load_predictions(args.predictions_path)

    if wt_info is None:
        print('ERROR: No warning_time_information. Re-run evaluate_strict.py with --head_times')
        return

    print(f'Loading event metadata: {args.data_path} (split={args.split})')
    em_test = load_event_metadata_test(args.data_path, args.split)
    print(f'  {len(em_test)} test events, {len(wt_info)} events in pkl')

    if len(wt_info) != len(em_test):
        print(f'WARNING: event count mismatch ({len(wt_info)} vs {len(em_test)})')

    with h5py.File(args.data_path, 'r') as f:
        thresholds = f['metadata']['pga_thresholds'][()]
    pga_labels = [f'{t*100:.0f}%g' for t in thresholds]

    pga_pct_map = {round(t * 100): i for i, t in enumerate(thresholds)}
    if args.pga_level.strip().lower() == 'all':
        pga_levels = list(range(len(pga_labels)))
    else:
        pga_levels = []
        for val in args.pga_level.split(','):
            pct = int(val.strip())
            if pct not in pga_pct_map:
                print(f'ERROR: --pga_level {pct} not in dataset. '
                      f'Available: {list(pga_pct_map.keys())}')
                return
            pga_levels.append(pga_pct_map[pct])
    print(f'  Per-event plots will use PGA levels: '
          f'{[pga_labels[i] for i in pga_levels]}')

    if lead_times is None:
        lead_time_indices = [2]
    elif args.lead_time is None:
        lead_time_indices = [min(2, len(lead_times) - 1)]
        print(f'  Fig9 lead time: {lead_times[lead_time_indices[0]]}s (default)')
    elif args.lead_time.strip().lower() == 'all':
        lead_time_indices = list(range(len(lead_times)))
        print(f'  Fig9 lead time: ALL ({list(lead_times)})')
    else:
        try:
            t_val = float(args.lead_time)
        except ValueError:
            print(f'ERROR: --lead_time must be a number or "all", got {args.lead_time!r}')
            return
        diffs = [abs(t - t_val) for t in lead_times]
        idx = int(np.argmin(diffs))
        if diffs[idx] > 0.1:
            print(f'  WARNING: --lead_time {t_val} not exact, '
                  f'using closest: {lead_times[idx]}s')
        lead_time_indices = [idx]
        print(f'  Fig9 lead time: {lead_times[idx]}s (index {idx})')
    lead_time_idx = lead_time_indices[0]

    pred_times_full, true_times, dists, mag = extract_arrays_full(
        wt_info, em_test, args.mag_key)

    n_alpha = pred_times_full.shape[2]
    print(f'  Alpha levels: {n_alpha}')
    if alpha is not None:
        print(f'  Alpha values: {alpha}')
    print(f'  PGA thresholds: {pga_labels}')
    print(f'  Total stations: {len(dists)}')
    for i, lbl in enumerate(pga_labels):
        n_exc = np.sum(~np.isnan(true_times[:, i]))
        print(f'    {lbl}: {n_exc} exceedances')

    n_levels = true_times.shape[1]
    best_alphas = []
    valid_levels = []
    for level in range(n_levels):
        f1s = []
        for ai in range(n_alpha):
            _, _, f = compute_prec_recall(pred_times_full, true_times, level, ai)
            f1s.append(f)
        if np.all(np.isnan(f1s)):
            print(f'  WARNING: {pga_labels[level]} has no valid predictions at any alpha — skipping')
        else:
            best_alphas.append(int(np.nanargmax(f1s)))
            valid_levels.append(level)

    if len(valid_levels) < n_levels:
        old_to_new = {old: new for new, old in enumerate(valid_levels)}
        pred_times_full = pred_times_full[:, valid_levels, :]
        true_times = true_times[:, valid_levels]
        pga_labels = [pga_labels[i] for i in valid_levels]
        pga_levels = [old_to_new[i] for i in pga_levels if i in old_to_new]

    if not valid_levels:
        print(
            '\nNo PGA threshold has a usable precision/recall value: none of the '
            'evaluated records exceeded any threshold, so there is nothing to '
            'score. This is expected when evaluating a small subset of events '
            '(for example with --limit_eval), since strong shaking is rare. '
            'Evaluate more events, or a split that contains larger earthquakes.'
        )
        return

    cls_alphas = None
    if args.alphas_from:
        best_alphas, cls_alphas = alphas_from_csv(args.alphas_from, alpha, pga_labels)
        print(f'  Alphas from {args.alphas_from}:')
        print(f'    lead-time  {[float(alpha[i]) for i in best_alphas]}')
        print(f'    full-trace {[float(alpha[i]) for i in cls_alphas]}')

    sns.set(font_scale=1.3)
    sns.set_style('ticks')

    # plot_event_timeline and plot_station_probability_distributions are kept
    # but not called: one figure per event per threshold. To enable, call them
    # here with event_indices, positions into em_test.reset_index(drop=True).

    print('\n=== Writing results summary ===')
    write_summary(pred_times_full, true_times, dists, mag, pga_labels, alpha,
                  wt_info, em_test, output_dir, args.label, best_alphas,
                  raw_preds=raw_preds, lead_times=lead_times, thresholds=thresholds,
                  data_path=args.data_path, mag_key=args.mag_key,
                  blacklist=args.blacklist, cls_alphas=cls_alphas,
                  alphas_from=args.alphas_from)

    print(f'\nAll outputs saved to: {output_dir}/')

    if args.paper_figures:
        from paper_figures import make_paper_plots

        matplotlib.rcParams.update(matplotlib.rcParamsDefault)

        forced_event_idx = None
        if args.paper_event_id is not None:
            em_reset = em_test.reset_index(drop=True)
            ekey = next((c for c in ('event_id', '#EventID', 'KiK_File', 'EVENT')
                         if c in em_reset.columns), em_reset.columns[0])
            matches = em_reset.index[
                em_reset[ekey].astype(str) == str(args.paper_event_id)]
            if len(matches):
                forced_event_idx = int(matches[0])
                print(f'  --paper_event_id {args.paper_event_id} -> index '
                      f'{forced_event_idx}')
            else:
                print(f'  WARNING: --paper_event_id {args.paper_event_id} not in '
                      f'this split; falling back to automatic selection')

        make_paper_plots(
            output_dir=output_dir,
            pred_times_full=pred_times_full,
            true_times=true_times,
            mag=mag,
            pga_labels=pga_labels,
            alpha=alpha,
            wt_info=wt_info,
            em_test=em_test,
            best_alphas=best_alphas,
            raw_preds=raw_preds,
            lead_times=lead_times,
            thresholds=thresholds,
            data_path=args.data_path,
            mag_key=args.mag_key,
            lead_time_indices=lead_time_indices,
            pga_levels=pga_levels,
            forced_event_idx=forced_event_idx,
            blacklist=args.blacklist,
            dense_preds=args.dense_preds,
            cls_alphas=cls_alphas,
        )


if __name__ == '__main__':
    main()
