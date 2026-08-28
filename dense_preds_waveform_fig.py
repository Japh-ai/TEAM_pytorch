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
"""Recompute mixture parameters on a dense time grid.

evaluate_strict.py stores the full mixture (w, mu, sigma) only at the seven
evaluation cutouts. This re-runs inference for selected events on a 0.2 s
grid, so a continuous curve can be drawn instead of seven points.

Existing pkl files are read-only, and only the selected events are computed.
`--verify <predictions.pkl>` checks that warning times recomputed from the
dense grid reproduce the stored ones exactly.

Usage:
  python dense_preds_waveform_fig.py \
      --experiment_path experiments/<run> \
      --output <run>/evaluation/test/dense_preds_waveform.pkl \
      --verify <run>/evaluation/test/predictions_fullcrossings.pkl \
      --use_flexible_models --n_events 2 --mag_key magnitude
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(_HERE, "src"))
sys.path.append(os.path.join(_HERE, "src", "utils"))
sys.path.append(os.path.join(_HERE, "src", "data_loading"))

from evaluate_strict import load_pytorch_model_debug, model_predict
from data_loading import loader
from utils import util


def verify_against_pkl(pred_pkl, dense_times, preds, selected_ids, id_to_idx):
    """Check dense-grid warning times reproduce the stored wt_info exactly."""
    from scipy.stats import norm

    with open(pred_pkl, "rb") as fh:
        _, _, _, _, wt_info, alpha = pickle.load(fh)
    if wt_info is None:
        print("VERIFY: pkl has no warning_time_information — skipped")
        return
    alpha = np.asarray(alpha)

    import h5py
    n_bad = 0
    for ev_id in selected_ids:
        idx = id_to_idx[ev_id]
        stored = np.asarray(wt_info[idx][0])        # (n_sta, n_thr, n_alpha)
        pga_pred = preds[ev_id]                     # (n_times, n_sta, K, 3)
        n_sta = min(stored.shape[0], pga_pred.shape[1])

        # Same computation as calculate_warning_times_strict
        thresholds = verify_against_pkl.thresholds
        for ti, log_level in enumerate(np.log10(thresholds * 9.81)):
            if ti >= stored.shape[1]:
                break
            prob = np.sum(
                pga_pred[:, :, :, 0] * (1 - norm.cdf(
                    (log_level - pga_pred[:, :, :, 1]) / pga_pred[:, :, :, 2])),
                axis=-1)                            # (n_times, n_sta)
            for aj, a in enumerate(alpha):
                exc = prob > a
                exc = np.pad(exc, ((1, 0), (0, 0)), mode="constant")
                first = np.argmax(exc, axis=0) - 1
                recomputed = np.where(first < 0, np.nan,
                                      dense_times[np.clip(first, 0, None)])
                ref = stored[:n_sta, ti, aj]
                rec = recomputed[:n_sta]
                same = ((np.isnan(ref) & np.isnan(rec)) |
                        (np.abs(np.nan_to_num(ref) - np.nan_to_num(rec)) < 1e-6))
                n_bad += int((~same).sum())

    if n_bad == 0:
        print("VERIFY: dense warning times reproduce wt_info EXACTLY "
              "(all thresholds, all alphas, all stations)")
    else:
        print(f"VERIFY: {n_bad} mismatching entries — investigate before use")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment_path", required=True,
                   help="Checkpoint dir containing config.json")
    p.add_argument("--weight_file", default=None)
    p.add_argument("--output", required=True, help="Output pkl path")
    p.add_argument("--verify", default=None,
                   help="predictions pkl to verify warning times against")
    p.add_argument("--n_events", type=int, default=2,
                   help="Top-magnitude events (must match the figure)")
    p.add_argument("--event_ids", default=None,
                   help="Comma-separated ids; overrides --n_events")
    p.add_argument("--mag_key", default="magnitude")
    p.add_argument("--blind_time", type=float, default=0.5)
    p.add_argument("--dt", type=float, default=0.2)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--sampling_rate", type=int, default=100)
    p.add_argument("--use_flexible_models", action="store_true")
    p.add_argument("--dataset_id", type=int, default=None)
    p.add_argument("--extra_blacklist", default=None,
                   help="""Comma-separated extra station codes to drop, on top
                        of the config blacklist. Diagnostic only: use it to
                        test whether a late-arriving station is responsible
                        for a step in the prediction. Write the result to a
                        separate --output so the production pkl is kept.""")
    args = p.parse_args()

    config = json.load(open(os.path.join(args.experiment_path, "config.json")))
    training_params = config["training_params"]

    if args.dataset_id is not None:
        generator_params = training_params.get(
            "generator_params", [training_params.copy()])[args.dataset_id]
        data_path = training_params["data_path"][args.dataset_id]
        n_datasets = len(training_params["data_path"])
    else:
        generator_params = training_params.get(
            "generator_params", [training_params.copy()])[0]
        dp = training_params["data_path"]
        data_path = dp[0] if isinstance(dp, list) else dp
        n_datasets = len(dp) if isinstance(dp, list) else 1

    no_event_token = config["model_params"].get("no_event_token", False)
    n_pga_targets = config["model_params"].get("n_pga_targets", 0)
    max_stations = config["model_params"]["max_stations"]

    station_blacklist = generator_params.get("station_blacklist", None)
    if args.extra_blacklist:
        base = []
        if isinstance(station_blacklist, str):
            with open(station_blacklist) as fh:
                base = [ln.strip() for ln in fh
                        if ln.strip() and not ln.strip().startswith("#")]
        elif station_blacklist:
            base = list(station_blacklist)
        extra = [s.strip() for s in args.extra_blacklist.split(",") if s.strip()]
        station_blacklist = base + extra
        print(f"DIAGNOSTIC: also dropping {extra} "
              f"-> station axis no longer matches predictions.pkl")

    event_metadata, data, _ = loader.load_events(
        data_path,
        parts=(False, False, True),
        shuffle_train_dev=False,
        custom_split=generator_params.get("custom_split", None),
        limit=None,
        station_blacklist=station_blacklist,
    )
    print(f"Loaded {len(event_metadata)} test events from {data_path}")

    event_key = "#EventID"
    for cand in ["KiK_File", "#EventID", "EVENT", "event_id"]:
        if cand in event_metadata.columns:
            event_key = cand
            break

    em_reset = event_metadata.reset_index(drop=True)
    if args.event_ids:
        wanted = {s.strip() for s in args.event_ids.split(",") if s.strip()}
        selected = [i for i in range(len(em_reset))
                    if str(em_reset.iloc[i][event_key]) in wanted]
    else:
        # Same selection rule as paper_fig_waveform_warning in paper_figures.py
        selected = em_reset.nlargest(args.n_events, args.mag_key).index.tolist()
    sel_ids = [str(em_reset.iloc[i][event_key]) for i in selected]
    print(f"Selected events: {sel_ids}")

    model = load_pytorch_model_debug(
        config, args.experiment_path, args.weight_file, n_datasets, data,
        use_flexible_models=args.use_flexible_models)

    times = np.arange(args.blind_time, 25, args.dt)
    print(f"Dense grid: {len(times)} cutouts, {times[0]:.1f} … {times[-1]:.1f} s")

    generator_params = dict(generator_params)
    generator_params["magnitude_resampling"] = 1
    generator_params["batch_size"] = args.batch_size
    generator_params["transform_target_only"] = generator_params.get(
        "transform_target_only", True)
    generator_params["upsample_high_station_events"] = None
    generator_params["translate"] = False

    out = {}
    for i in selected:
        ev_id = str(em_reset.iloc[i][event_key])
        em_tmp = em_reset.iloc[i:i + 1]
        data_tmp = {k: v[i:i + 1] for k, v in data.items()}

        generator = util.PreloadedEventGenerator(
            data=data_tmp,
            event_metadata=em_tmp,
            coords_target=True,
            cutout=(0, 3000),
            pga_targets=n_pga_targets,
            max_stations=max_stations,
            sampling_rate=args.sampling_rate,
            select_first=True,
            shuffle=False,
            pga_mode=True,
            **generator_params,
        )
        cutout_generator = util.CutoutGenerator(
            generator, times, sampling_rate=args.sampling_rate)

        predictions = model_predict(model, cutout_generator)
        pga_pred = predictions if no_event_token else predictions[2]
        pga_pred = pga_pred.reshape((len(times), -1) + pga_pred.shape[2:])
        pga_pred = pga_pred[:, :len(generator.pga[0])]

        out[ev_id] = np.asarray(pga_pred)
        print(f"  {ev_id}: {out[ev_id].shape}  (n_times, n_sta, K, 3)")

    if args.verify and args.extra_blacklist:
        print("VERIFY: skipped — --extra_blacklist changes the station set, "
              "so warning times are not expected to match wt_info")
    elif args.verify:
        import h5py
        with h5py.File(data_path, "r") as f:
            verify_against_pkl.thresholds = f["metadata"]["pga_thresholds"][()]
        id_to_idx = {str(em_reset.iloc[i][event_key]): i for i in selected}
        verify_against_pkl(args.verify, times, out, sel_ids, id_to_idx)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as fh:
        pickle.dump({"times": times, "preds": out}, fh)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
