# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
"""Patch predictions.pkl to use the dataset's pga_times_full array.

Requires a dataset that stores a pga_times_full array alongside pga_times.

Usage:
    python patch_predictions_fullcrossings.py \
        --predictions_path .../evaluation/test/predictions.pkl \
        --orig_hdf5 data/chile.hdf5 --new_hdf5 data/chile.hdf5 \
        --blacklist configs/blacklist_chile.txt \
        --out predictions_fullcrossings.pkl
"""
import argparse
import pickle
import numpy as np
import h5py
import pandas as pd

from src.data_loading import loader

SAMPLING_RATE = 100.0
TIME_BEFORE = 5.0   # seconds before P-pick stored in window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--predictions_path', required=True)
    ap.add_argument('--orig_hdf5', default='data/chile.hdf5',
                    help='Original HDF5 used to generate predictions.pkl (for event ordering)')
    ap.add_argument('--new_hdf5', required=True,
                    help='HDF5 carrying the pga_times_full array')
    ap.add_argument('--blacklist', default=None)
    ap.add_argument('--split', default='test_2014')
    ap.add_argument('--out', required=True,
                    help='Output path for patched predictions pkl')
    args = ap.parse_args()

    # ── Load original predictions ──────────────────────────────────────────
    with open(args.predictions_path, 'rb') as f:
        full = pickle.load(f)
    times, a2, a3, raw_preds, wt_info, alpha = full
    print(f"Loaded {len(wt_info)} events from predictions.pkl")

    # ── Load event metadata from the ORIGINAL HDF5 (same order as predictions.pkl) ──
    em = pd.read_hdf(args.orig_hdf5, 'metadata/event_metadata')
    mask = loader.TrainDevTestSplitter.run_method(em, args.split, False, (False, False, True))
    em_test = em[mask].reset_index(drop=True)
    print(f"Test split ({args.split}) from original HDF5: {len(em_test)} events")

    # ── Resolve event key ──────────────────────────────────────────────────
    event_key = 'event_id'
    for cand in ['KiK_File', '#EventID', 'EVENT', 'event_id']:
        if cand in em_test.columns:
            event_key = cand
            break

    # ── Blacklist ──────────────────────────────────────────────────────────
    blacklist_set = None
    if args.blacklist:
        with open(args.blacklist) as fh:
            blacklist_set = {ln.strip() for ln in fh
                             if ln.strip() and not ln.strip().startswith('#')}
        print(f"Blacklist: {len(blacklist_set)} stations")

    # ── Patch true_times from pga_times_full ──────────────────────────────
    # pga_times_full from the new HDF5 for events that weren't skipped.
    n_changed = 0
    n_skipped = 0
    new_wt_info = []
    wt_idx = 0
    with h5py.File(args.orig_hdf5, 'r') as f_orig, \
         h5py.File(args.new_hdf5, 'r') as f_new:
        g_orig = f_orig['data']
        g_new = f_new['data']
        for _, ev in em_test.iterrows():
            ev_id = str(ev[event_key])

            if ev_id not in g_orig:
                n_skipped += 1
                continue
            g_ev_orig = g_orig[ev_id]
            pga_times_check = g_ev_orig['pga_times'][()]
            if blacklist_set is not None and 'stations' in g_ev_orig:
                stations = [s.decode() if isinstance(s, bytes) else s
                            for s in g_ev_orig['stations'][...]]
                keep = np.array([c not in blacklist_set for c in stations], dtype=bool)
                pga_times_check = pga_times_check[keep]
            if pga_times_check.shape[0] == 0:
                n_skipped += 1
                continue

            # This event was in predictions.pkl — load pga_times_full from new HDF5
            pred, true_old, dist = wt_info[wt_idx]
            wt_idx += 1

            g_ev_new = g_new[ev_id]
            pga_times_pre = g_ev_new['pga_times_full'][()]
            if blacklist_set is not None and 'stations' in g_ev_new:
                stations = [s.decode() if isinstance(s, bytes) else s
                            for s in g_ev_new['stations'][...]]
                keep = np.array([c not in blacklist_set for c in stations], dtype=bool)
                if not keep.all():
                    pga_times_pre = pga_times_pre[keep]


            true_new = true_old.copy()
            N_SAMPLES = int(SAMPLING_RATE * (TIME_BEFORE + 25.0))  # 3000 samples = 30s window
            nan_mask = np.isnan(true_old)                      

            late_mask = nan_mask & (pga_times_pre >= N_SAMPLES)
            true_new[late_mask] = (
                pga_times_pre[late_mask] / SAMPLING_RATE - TIME_BEFORE
            )

            if late_mask.any():
                n_changed += 1
            new_wt_info.append((pred, true_new, dist))

    print(f"Skipped {n_skipped} events (no stations after blacklisting)")
    assert wt_idx == len(wt_info), (
        f"wt_info consumed {wt_idx} entries but pkl has {len(wt_info)}"
    )

    print(f"Events with changed crossing times: {n_changed} / {len(wt_info)}")

    # ── Save patched predictions ───────────────────────────────────────────
    patched = (times, a2, a3, raw_preds, new_wt_info, alpha)
    with open(args.out, 'wb') as f:
        pickle.dump(patched, f, protocol=4)
    print(f"Saved → {args.out}")


if __name__ == '__main__':
    main()
