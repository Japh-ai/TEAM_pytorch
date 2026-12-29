# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
"""Distributions of the training, validation and test sets, overlaid.

    python paper_split_distributions.py --output_dir figures

Six panels, each in per cent of its split so the shapes can be compared directly:
magnitude and PGA as the percentage at or above each value (so the sparse tail
stays readable, and the dotted lines in the PGA panel mark the 1, 2, 5, 10 and
20%g thresholds), and depth, hypocentral distance, stations per event and event
latitude as histograms. The split (test year, train/validation shuffle and
force_train_events) is read from the training config, so the sets are the ones
the model was trained, validated and tested on. Stations in the blacklist are
removed, and events left without a station are dropped.
"""
import json
import argparse
import os

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from paper_figures import COL2, PALETTE, PAPER_RC, _save_pdf_png
from src.data_loading import loader

TITLE = "Distributions of the training, validation and test sets"
SPLITS = ["Training set", "Validation set", "Test set"]
PARTS = [(True, False, False), (False, True, False), (False, False, True)]
THRESHOLDS = [0.01, 0.02, 0.05, 0.10, 0.20]
G = 9.81
EARTH_RADIUS_KM = 6371.0


def hypocentral_km(lat, lon, depth, coords):
    la1, lo1 = np.radians(lat), np.radians(lon)
    la2, lo2 = np.radians(coords[:, 0]), np.radians(coords[:, 1])
    a = (np.sin((la2 - la1) / 2) ** 2
         + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2)
    epi = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    return np.sqrt(epi ** 2 + depth ** 2)


def load_records(data_path, blacklist_path, events):
    with open(blacklist_path) as fh:
        blacklist = {ln.strip() for ln in fh if ln.strip() and not ln.startswith("#")}
    n = len(events)
    keep = np.zeros(n, dtype=bool)
    n_sta = np.zeros(n, dtype=int)
    dist, pga = [None] * n, [None] * n
    with h5py.File(data_path, "r") as f:
        for i, ev in enumerate(events.itertuples()):
            g = f["data"][str(ev.event_id)]
            stations = np.array([s.decode() for s in g["stations"][...]])
            k = ~np.isin(stations, list(blacklist))
            if not k.any():
                continue
            keep[i] = True
            n_sta[i] = k.sum()
            dist[i] = hypocentral_km(ev.latitude, ev.longitude, ev.depth_km,
                                     g["coords"][...][k])
            pga[i] = 100 * 10 ** g["pga"][...][k] / G
    return keep, n_sta, dist, pga


def step(ax, values, bins, color, label):
    counts, edges = np.histogram(values, bins)
    ax.stairs(100 * counts / counts.sum(), edges, color=color, lw=1.2, label=label)


def plain_log(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{v:f}".rstrip("0").rstrip(".")))
    axis.set_minor_locator(NullLocator())


def survival(ax, values, color, label):
    x = np.sort(values)
    pct = 100 * (1.0 - np.arange(len(x)) / len(x))
    ax.step(x, pct, where="post", color=color, lw=1.2, label=label)


def style(ax, letter, xlabel, ylabel="Fraction", right=False):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="0.88", lw=0.4, zorder=0)
    ax.tick_params(axis="both", which="major", length=3, labelsize=8)
    ax.text(0.98 if right else 0.02, 0.97, f"{letter})", transform=ax.transAxes,
            ha="right" if right else "left", va="top", fontsize=9, fontweight="bold",
            color="0.1")


def plot(events, masks, n_sta, dist, pga):
    fig, axes = plt.subplots(2, 3, figsize=(COL2, 4.8), constrained_layout=True)
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.06, wspace=0.12, hspace=0.08)
    (a_mag, a_dep, a_dst), (a_sta, a_pga, a_lat) = axes
    mags = events["magnitude"].to_numpy()
    deps = events["depth_km"].to_numpy()
    lats = events["latitude"].to_numpy()
    for name, mask, color in zip(SPLITS, masks, PALETTE):
        idx = np.flatnonzero(mask)
        d = np.concatenate([dist[i] for i in idx])
        p = np.concatenate([pga[i] for i in idx])
        label = name
        survival(a_mag, mags[mask], color, label)
        step(a_dep, deps[mask], np.arange(-10, 260, 10), color, label)
        step(a_dst, d, np.arange(0, 460, 20), color, label)
        step(a_sta, n_sta[mask], np.arange(0.5, 26.5, 1), color, label)
        survival(a_pga, p, color, label)
        step(a_lat, lats[mask], np.arange(-46, -16.9, 1), color, label)

    a_mag.set_yscale("log")
    a_mag.set_xlim(1, 8.6)
    a_mag.set_ylim(1.5e-3, 160)
    plain_log(a_mag.yaxis, [100, 10, 1, 0.1, 0.01])
    style(a_mag, "a", "Magnitude", "Events ≥ M [%]", right=True)
    style(a_dep, "b", "Depth [km]", "Events [%]", right=True)
    style(a_dst, "c", "Hypocentral distance [km]", "Records [%]")
    style(a_sta, "d", "Stations per event", "Events [%]")
    a_pga.set_xscale("log")
    a_pga.set_yscale("log")
    a_pga.set_xlim(0.01, 100)
    a_pga.set_ylim(2e-4, 160)
    plain_log(a_pga.xaxis, [0.01, 0.1, 1, 10, 100])
    plain_log(a_pga.yaxis, [100, 10, 1, 0.1, 0.01, 0.001])
    for t in THRESHOLDS:
        a_pga.axvline(100 * t, color="0.6", lw=0.4, ls=":", zorder=0)
    style(a_pga, "e", "PGA [%g]", "Records ≥ PGA [%]", right=True)
    a_lat.axvspan(-26, -16.9, color="0.93", zorder=0, lw=0)
    a_lat.text(-25.4, 0.6, "north of 26°S", transform=a_lat.get_xaxis_transform(),
               ha="left", va="center", rotation=90, fontsize=7, color="0.35")
    a_lat.set_xlim(-46, -16.9)
    style(a_lat, "f", "Event latitude [°]", "Events [%]")

    handles, labels = a_mag.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle(TITLE, fontsize=9.5, fontweight="bold")
    return fig


def split_masks(events, keep, gen):
    masks = []
    for parts in PARTS:
        mask = loader.TrainDevTestSplitter.run_method(
            events, gen.get("custom_split"), gen.get("shuffle_train_dev", False), parts)
        if gen.get("force_train_events"):
            mask = loader._force_into_train(
                events, "event_id", mask, gen["force_train_events"],
                gen.get("custom_split"), gen.get("shuffle_train_dev", False), parts)
        masks.append(mask & keep)
    return masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/chile_pga.json")
    ap.add_argument("--data_path", default="data/chile.hdf5")
    ap.add_argument("--output_dir", default="figures")
    args = ap.parse_args()

    with open(args.config) as fh:
        config = json.load(fh)
    tp = config["training_params"]
    gen = tp.get("generator_params", [tp])[0]

    os.makedirs(args.output_dir, exist_ok=True)
    events = pd.read_hdf(args.data_path, "metadata/event_metadata")
    keep, n_sta, dist, pga = load_records(args.data_path, gen["station_blacklist"], events)
    masks = split_masks(events, keep, gen)
    with plt.rc_context(PAPER_RC):
        _save_pdf_png(plot(events, masks, n_sta, dist, pga), args.output_dir,
                      "fig_split_distributions")


if __name__ == "__main__":
    main()
