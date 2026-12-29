# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
"""Decision levels chosen on the validation set, scored on the test set.

    python alpha_validation.py --run experiments/<run>

Needs <run>/evaluation/dev/predictions.pkl (evaluate_strict.py without --test,
with --head_times) and <run>/evaluation/test/predictions_fullcrossings.pkl.
Writes into <run>/evaluation/alpha_validation/.

For both scoring conventions (lead-time and full-trace), alpha is chosen on
validation and applied unchanged to the test set:

    per_threshold   F1-optimal alpha per threshold up to 5%g; 10%g and 20%g reuse
                    the 5%g value, since validation holds too few exceedances there
    test_optimal    F1-optimal on the test set itself, for reference only (an
                    upper bound, since the test data choose the level)

The validation split is rebuilt from the run's config.json, including
force_train_events, so it is the set the model was validated on.
"""
import argparse
import json
import os
import pickle

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation_metrics import (extract_arrays_full, load_event_metadata_test,
                                load_full_trace_pga, pr_auc)
from paper_figures import COL2, PAPER_RC, _save_pdf_png, _threshold_colors
from src.data_loading import loader

SAMPLING_RATE = 100.0
TIME_BEFORE = 5.0
N_SAMPLES = int(SAMPLING_RATE * (TIME_BEFORE + 25.0))
CARRY_FROM = 2
CONVENTIONS = {"lead_time": "Lead-time scoring", "full_trace": "Full-trace classification"}
RULES = ["per_threshold", "test_optimal"]


def read_blacklist(path):
    with open(path) as fh:
        return {ln.strip() for ln in fh if ln.strip() and not ln.strip().startswith("#")}


def add_late_crossings(wt_info, event_metadata, data_path, blacklist):
    out = []
    with h5py.File(data_path, "r") as f:
        for (pred, true, dist), event_id in zip(wt_info, event_metadata["event_id"].astype(str)):
            g = f["data"][event_id]
            keep = np.array([s.decode() not in blacklist for s in g["stations"][...]])
            full = g["pga_times_full"][()][keep]
            if full.shape[0] != len(dist):
                raise ValueError(f"event {event_id}: {full.shape[0]} stations in the HDF5, "
                                 f"{len(dist)} in the predictions")
            true = np.array(true, dtype=float).copy()
            late = np.isnan(true) & (full >= N_SAMPLES)
            true[late] = full[late] / SAMPLING_RATE - TIME_BEFORE
            out.append((pred, true, dist))
    return out


def counts(pred_times_full, true_times, pga_exceeded):
    n_lv, n_a = pred_times_full.shape[1], pred_times_full.shape[2]
    res = {c: np.zeros((n_lv, n_a, 3), dtype=int) for c in CONVENTIONS}
    for ai in range(n_a):
        pred = pred_times_full[:, :, ai]
        late = (true_times - pred) <= 0
        timely = ~np.isnan(true_times - pred) & ~late
        res["lead_time"][:, ai, 0] = timely.sum(0)
        res["lead_time"][:, ai, 1] = (~np.isnan(pred) & ~late).sum(0)
        res["lead_time"][:, ai, 2] = (~np.isnan(true_times)).sum(0)
        warned = ~np.isnan(pred)
        res["full_trace"][:, ai, 0] = (warned & pga_exceeded).sum(0)
        res["full_trace"][:, ai, 1] = warned.sum(0)
        res["full_trace"][:, ai, 2] = pga_exceeded.sum(0)
    return res


def prf(c):
    tp, n_warn, n_exc = c[..., 0].astype(float), c[..., 1].astype(float), c[..., 2].astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n_warn > 0, tp / n_warn, np.nan)
        r = np.where(n_exc > 0, tp / n_exc, np.nan)
        f = np.where(p + r > 0, 2 * p * r / (p + r), np.nan)
    return p, r, f


def first_argmax(f1):
    return int(np.nanargmax(f1)) if not np.all(np.isnan(f1)) else None


def choose(val, test):
    n_lv = val.shape[0]
    _, _, f_val = prf(val)
    _, _, f_test = prf(test)
    per = [first_argmax(f_val[lv]) for lv in range(CARRY_FROM + 1)]
    per += [per[CARRY_FROM]] * (n_lv - CARRY_FROM - 1)
    oracle = [first_argmax(f_test[lv]) for lv in range(n_lv)]
    return {"per_threshold": per, "test_optimal": oracle}


def lead_time_median(pred_times_full, true_times, level, ai):
    lead = true_times[:, level] - pred_times_full[:, level, ai]
    lead = lead[lead > 0]
    return float(np.median(lead)) if len(lead) else np.nan


def score(run, data_path, blacklist_path, split, mag_key):
    config = json.load(open(os.path.join(run, "config.json")))
    gen = config["training_params"].get("generator_params", [config["training_params"]])[0]
    force = gen.get("force_train_events")
    blacklist = read_blacklist(blacklist_path)

    times_, _, _, _, wt_dev, alpha = pickle.load(
        open(os.path.join(run, "evaluation", "dev", "predictions.pkl"), "rb"))
    em_dev, _, _ = loader.load_events(
        data_path, parts=(False, True, False),
        shuffle_train_dev=gen.get("shuffle_train_dev", False),
        custom_split=gen.get("custom_split"), data_keys=["p_picks"],
        station_blacklist=blacklist_path, event_blacklist=gen.get("event_blacklist"),
        force_train_events=force)
    if len(em_dev) != len(wt_dev):
        raise ValueError(f"validation: {len(em_dev)} events in the split, "
                         f"{len(wt_dev)} in the predictions")
    if force and em_dev["event_id"].astype(str).isin([str(x) for x in force]).any():
        raise ValueError("a forced training event is in the validation set")
    wt_dev = add_late_crossings(wt_dev, em_dev, data_path, blacklist)

    _, _, _, _, wt_test, alpha_test = pickle.load(
        open(os.path.join(run, "evaluation", "test", "predictions_fullcrossings.pkl"), "rb"))
    if list(alpha) != list(alpha_test):
        raise ValueError(f"alpha grids differ: {alpha} vs {alpha_test}")
    em_test = load_event_metadata_test(data_path, split)

    with h5py.File(data_path, "r") as f:
        thresholds = f["metadata"]["pga_thresholds"][()]
    log_thr = np.log10(thresholds * 9.81)

    out = {}
    for name, wt, em in [("validation", wt_dev, em_dev), ("test", wt_test, em_test)]:
        pred, true, _, _ = extract_arrays_full(wt, em, mag_key)
        pga = load_full_trace_pga(data_path, em, blacklist_path)
        if len(pga) != len(true):
            raise ValueError(f"{name}: {len(pga)} full-trace rows, {len(true)} predictions")
        out[name] = dict(pred=pred, true=true,
                         counts=counts(pred, true, pga[:, None] >= log_thr[None, :]))
    return out, np.asarray(alpha), thresholds, len(em_dev), len(em_test)


def table(res, alpha, thresholds):
    labels = [f"{round(t * 100)}%g" for t in thresholds]
    rows = []
    for conv in CONVENTIONS:
        val, test = res["validation"]["counts"][conv], res["test"]["counts"][conv]
        p_t, r_t, f_t = prf(test)
        _, _, f_v = prf(val)
        for rule, idx in choose(val, test).items():
            for lv, ai in enumerate(idx):
                row = dict(convention=conv, rule=rule, threshold=labels[lv],
                           alpha=float(alpha[ai]) if ai is not None else np.nan)
                if ai is not None:
                    row.update(precision=p_t[lv, ai], recall=r_t[lv, ai], f1=f_t[lv, ai],
                               true_warnings=test[lv, ai, 0], warnings=test[lv, ai, 1],
                               exceedances=test[lv, ai, 2],
                               validation_f1=f_v[lv, ai],
                               validation_exceedances=val[lv, ai, 2],
                               auc=pr_auc(*prf(test[lv])[:2]))
                    if conv == "lead_time":
                        row["lead_time_median_s"] = lead_time_median(
                            res["test"]["pred"], res["test"]["true"], lv, ai)
                rows.append(row)
    return pd.DataFrame(rows)


def write_summary(df, path, run, n_val, n_test):
    lines = [f"Decision levels chosen on validation, scored on test: {run}",
             f"Validation events: {n_val}   Test events: {n_test}", "",
             "per_threshold: F1-optimal on validation up to 5%g; 10%g and 20%g use the 5%g alpha",
             "test_optimal:  F1-optimal on the test set (reference, upper bound)", ""]
    for conv, title in CONVENTIONS.items():
        lines += [title, "-" * 96,
                  f"{'Threshold':>9} {'Rule':>14} {'alpha':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}"
                  f" {'TP':>5} {'Warn':>5} {'Exc':>5} {'Val F1':>7} {'Val exc':>8}"
                  + (f" {'Lead med s':>10}" if conv == "lead_time" else "")]
        sub = df[df.convention == conv]
        for thr in sub.threshold.unique():
            for _, r in sub[sub.threshold == thr].iterrows():
                lines.append(
                    f"{thr:>9} {r.rule:>14} {r.alpha:6.2f} {r.precision:6.3f} {r.recall:6.3f}"
                    f" {r.f1:6.3f} {int(r.true_warnings):5d} {int(r.warnings):5d}"
                    f" {int(r.exceedances):5d} {r.validation_f1:7.3f}"
                    f" {int(r.validation_exceedances):8d}"
                    + (f" {r.lead_time_median_s:10.2f}" if conv == "lead_time" else ""))
            lines.append("")
    open(path, "w").write("\n".join(lines))


FIG_ROWS = [("full_trace", "Aggregate"), ("lead_time", "Timing required")]
FIG_TITLE = "Decision levels chosen on the validation set and on the test set"


def figure(res, df, alpha, thresholds, out_dir):
    labels = [f"{round(t * 100)}%g" for t in thresholds]
    colors = _threshold_colors(len(labels))
    marks = {"test_optimal": dict(marker="o", ms=7.5, mfc="white", mew=1.1, label="Test-optimal α"),
             "per_threshold": dict(marker="o", ms=5.5, mew=0.6, label="Validation-selected α*")}
    fig, axes = plt.subplots(2, len(labels), figsize=(COL2, 3.8), sharex=True, sharey=True,
                             constrained_layout=True)
    for row, (conv, title) in enumerate(FIG_ROWS):
        p, r, _ = prf(res["test"]["counts"][conv])
        for lv, ax in enumerate(axes[row]):
            for f1_iso in (0.3, 0.5, 0.7):
                rr = np.linspace(0.001, 1, 300)
                with np.errstate(divide="ignore", invalid="ignore"):
                    pp = f1_iso * rr / (2 * rr - f1_iso)
                ok = (pp >= 0) & (pp <= 1)
                ax.plot(rr[ok], pp[ok], color="0.85", lw=0.4, zorder=0)
            ax.plot(r[lv], p[lv], "-", color=colors[lv], lw=1.0, zorder=2)
            ax.plot(r[lv], p[lv], "o", color=colors[lv], ms=1.8, mew=0, zorder=2)
            chosen = {}
            for rule in ["test_optimal", "per_threshold"]:
                sel = df[(df.convention == conv) & (df.rule == rule) & (df.threshold == labels[lv])]
                if sel.empty or np.isnan(sel.alpha.iloc[0]):
                    continue
                if int(sel.warnings.iloc[0]) == 0:
                    chosen[rule] = (int(np.argmin(np.abs(alpha - sel.alpha.iloc[0]))), None, None)
                    continue
                ai = int(np.argmin(np.abs(alpha - sel.alpha.iloc[0])))
                kw = dict(marks[rule]); kw.pop("label")
                face = kw.pop("mfc", colors[lv])
                ax.plot(r[lv, ai], p[lv, ai], linestyle="none", color=colors[lv], mfc=face,
                        mec="black", zorder=4 if rule != "test_optimal" else 3, **kw)
                chosen[rule] = (ai, r[lv, ai], p[lv, ai])
            for k, rule in enumerate(["test_optimal", "per_threshold"]):
                if rule not in chosen:
                    continue
                ai, x, _ = chosen[rule]
                yk = 0.17 - 0.11 * k
                kw = dict(marks[rule]); kw.pop("label"); face = kw.pop("mfc", colors[lv])
                kw["ms"] = kw["ms"] * 0.8
                ax.plot(0.07, yk, transform=ax.transAxes, linestyle="none",
                        color=colors[lv], mfc=face, mec="black", clip_on=False, **kw)
                name = "α" if rule == "test_optimal" else "α*"
                ax.text(0.14, yk, f"{name} = {alpha[ai]:.2f}", transform=ax.transAxes,
                        fontsize=6, ha="left", va="center")
                if x is None:
                    ax.text(0.96, 0.93, "α*: no warnings", transform=ax.transAxes,
                            fontsize=6, style="italic", color="0.3", ha="right", va="top")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
            ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
            ax.tick_params(labelsize=7.5, length=2.5)
            ax.grid(True, color="0.92", lw=0.4)
            if row == 0:
                ax.set_title(labels[lv], fontsize=8.5, fontweight="bold", pad=3)
            if row == 1:
                ax.set_xlabel("Recall", fontsize=8)
        axes[row, 0].set_ylabel(f"{'ab'[row]}) {title}\nPrecision", fontsize=8)
    handles = [plt.Line2D([], [], linestyle="none", color="0.5", mec="black",
                          mfc="white" if k == "test_optimal" else "0.5",
                          **{x: v for x, v in m.items() if x not in ("label", "mfc")})
               for k, m in marks.items()]
    fig.legend(handles, [m["label"] for m in marks.values()], loc="outside lower center",
               ncol=2, fontsize=7.5, frameon=False)
    fig.suptitle(FIG_TITLE, fontsize=9.5, fontweight="bold")
    _save_pdf_png(fig, out_dir, "fig_alpha_validation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data_path", default="data/chile.hdf5")
    ap.add_argument("--blacklist", default="configs/blacklist_chile.txt")
    ap.add_argument("--split", default="test_2014")
    ap.add_argument("--mag_key", default="magnitude")
    args = ap.parse_args()

    out_dir = os.path.join(args.run, "evaluation", "alpha_validation")
    os.makedirs(out_dir, exist_ok=True)
    res, alpha, thresholds, n_val, n_test = score(
        args.run, args.data_path, args.blacklist, args.split, args.mag_key)
    df = table(res, alpha, thresholds)
    df.to_csv(os.path.join(out_dir, "alpha_validation.csv"), index=False, float_format="%.4f")
    write_summary(df, os.path.join(out_dir, "alpha_validation.txt"), args.run, n_val, n_test)
    with plt.rc_context(PAPER_RC):
        figure(res, df, alpha, thresholds, out_dir)
    print(open(os.path.join(out_dir, "alpha_validation.txt")).read())


if __name__ == "__main__":
    main()
