#!/usr/bin/env python3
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
Evaluation, following TEAM's workflow.

Replicates the evaluation procedure of the reference TEAM implementation:
predictions at a set of cutout times, PGA statistics, and warning times.
Writes predictions.pkl and evaluate.txt under the experiment directory.
"""

import argparse
import os
import sys
import numpy as np
import json
import pickle
import sklearn.metrics as metrics
from geopy.distance import geodesic
from scipy.stats import norm
import torch
from tqdm import tqdm
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), "src", "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "src", "data_loading"))

import models
from data_loading import loader
from utils import util
from utils.util import generator_from_config
from models import EnsembleEvaluateModel

class Tee:
    """Mirror stdout to a file simultaneously — all print() calls get captured."""
    def __init__(self, filepath):
        self._file = open(filepath, "w", buffering=1, encoding="utf-8")
        self._stdout = sys.stdout
        sys.stdout = self

    def write(self, data):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        sys.stdout = self._stdout
        self._file.close()


try:
    from src import models_flexible as _models_flexible
except ImportError:
    try:
        import models_flexible as _models_flexible
    except ImportError:
        _models_flexible = None

def _strip_module_prefix(sd):
    """Strip module. prefix from state dict keys"""
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


def load_pytorch_model_debug(config, experiment_path, weight_file, n_datasets, data, use_flexible_models=False):
    """
    
    """

    mp = config["model_params"].copy()
    mp.pop("n_datasets", None)

    trace_length = data["waveforms"][0].shape[1]

    def _build_model(mp_):
        if use_flexible_models:
            if _models_flexible is None:
                raise ImportError("models_flexible not available")
            _, m = _models_flexible.build_flexible_transformer_model(
                config=mp_, trace_length=trace_length
            )
        else:
            _, m = models.build_transformer_model(
                **mp_, trace_length=trace_length, n_datasets=n_datasets
            )
        return m

    model = _build_model(mp)

    if weight_file is not None:
        weight_path = os.path.join(experiment_path, weight_file)
    else:
        cands = [
            x
            for x in os.listdir(experiment_path)
            if x.startswith("event") and x.endswith(".pth")
        ]
        weight_path = (
            os.path.join(experiment_path, sorted(cands)[-1]) if cands else None
        )

        if weight_path is None:
            for sub in os.listdir(experiment_path):
                subdir = os.path.join(experiment_path, sub)
                if os.path.isdir(subdir):
                    c2 = [
                        x
                        for x in os.listdir(subdir)
                        if x.startswith("event") and x.endswith(".pth")
                    ]
                    if c2:
                        weight_path = os.path.join(subdir, sorted(c2)[-1])
                        break

    if weight_path is None:
        raise FileNotFoundError(
            "No checkpoint matching 'event*.pth' found in experiment_path or subdirectories."
        )


    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    state = _strip_module_prefix(state)


    for suffix in ("coords_emb.rotation_matrix",):
        k = next((k for k in state.keys() if k.endswith(suffix)), None)
        if k is not None:
            R = state[k].cpu().numpy()
            angle = float(np.arctan2(R[1, 0], R[0, 0]))
            mp["rotation"] = angle
            model = _build_model(mp)
            break

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    try:
        batch_size = 1
        max_stations = mp.get("max_stations", 25)
        borehole = mp.get("borehole", False)
        n_channels = 6 if borehole else 3
        n_meta = 4 if borehole else 3
        n_samples = trace_length

        dummy_waveforms = torch.zeros(
            batch_size, max_stations, n_samples, n_channels, device=device
        )
        dummy_coords = torch.randn(batch_size, max_stations, n_meta, device=device)

        if mp.get("n_pga_targets", 0) > 0:
            dummy_pga_coords = torch.randn(
                batch_size, mp["n_pga_targets"], 3, device=device
            )
            dummy_inputs = [dummy_waveforms, dummy_coords, dummy_pga_coords]
        else:
            dummy_inputs = [dummy_waveforms, dummy_coords]

        model.eval()
        with torch.no_grad():
            _ = model(dummy_inputs)

    except Exception as e:
        print(f"Warm-up forward pass failed ({e}); continuing to weight loading.")

    model.load_state_dict(state, strict=True)


    return model


def model_predict(model, generator):
    """
    PyTorch model prediction.
    """
    model.eval()
    preds = []
    device = next(model.parameters()).device

    with torch.no_grad():
        for i in range(len(generator)):
            batch = generator[i]
            inputs = batch[0] if isinstance(batch, tuple) else batch

            if isinstance(inputs, (list, tuple)):
                inputs = [
                    (
                        torch.as_tensor(x, dtype=torch.float32, device=device)
                        if isinstance(x, np.ndarray)
                        else x
                    )
                    for x in inputs
                ]
            else:
                inputs = torch.as_tensor(inputs, dtype=torch.float32, device=device)

            out = model(inputs)
            if isinstance(out, (list, tuple)):
                preds.append([o.detach().cpu().numpy() for o in out])
            else:
                preds.append([out.detach().cpu().numpy()])

    if len(preds[0]) > 1:  # Multiple outputs
        concatenated = []
        for i in range(len(preds[0])):
            concatenated.append(np.concatenate([x[i] for x in preds]))
        result = concatenated
    else:  # Single output
        result = np.concatenate([x[0] for x in preds])

    return result


def predict_at_time_strict(
    model,
    time,
    data,
    event_metadata,
    batch_size,
    config,
    sampling_rate=100,
    pga=False,
    use_multiprocessing=True,
    no_event_token=False,
    dataset_id=None,
):
    """
    Follows TEAM's predict_at_time.
    """

    generator = generator_from_config(
        config,
        data,
        event_metadata,
        time,
        batch_size,
        sampling_rate,
        pga,
        dataset_id=dataset_id,
    )


    if pga:

        predictions = model_predict(model, generator)

        if no_event_token:
            mag_pred, loc_pred = [], []
            predictions = [
                predictions
            ]  
            pga_pred_idx = 0
        else:
            if hasattr(generator, "reverse_index"):
                mag_pred = predictions[0][generator.reverse_index[:-1]]
                loc_pred = predictions[1][generator.reverse_index[:-1]]
            else:
                mag_pred = predictions[0]
                loc_pred = predictions[1]
            pga_pred_idx = 2

        print(f"\n" + "="*60)
        print(f"PGA PREDICTION PROCESSING - DETAILED BREAKDOWN")
        print(f"="*60)
        print(f"Processing PGA predictions from index {pga_pred_idx}")
        pga_all = predictions[pga_pred_idx]
        print(f"Raw model output shape: {pga_all.shape}")
        if len(pga_all.shape) == 3:
            print(f"  Interpretation: ({pga_all.shape[0]} total_pga_predictions, {pga_all.shape[1]} mixture_components, {pga_all.shape[2]} MDN_params)")
            print(f"  Note: total_pga_predictions = all_events × all_time_points × targets_per_event")
        else:
            print(f"  Unexpected shape with {len(pga_all.shape)} dimensions")

        print(f"\nRAW MODEL OUTPUT SAMPLE (first 3 targets):")
        for i in range(min(3, pga_all.shape[0])):
            print(f"  Target {i}: {pga_all[i, 0, :]} (first mixture component MDN)")

        pga_pred = []

        if hasattr(generator, "reverse_index") and generator.reverse_index is not None:
            print(f"\nUSING REVERSE_INDEX METHOD:")
            print(f"reverse_index: {generator.reverse_index}")
            print(f"Number of events: {len(generator.reverse_index)-1}")

            for i, (start, end) in enumerate(
                zip(generator.reverse_index[:-1], generator.reverse_index[1:])
            ):
                sample_pga_pred = pga_all[start:end].reshape((-1,) + pga_all.shape[-2:])
                original_len = len(sample_pga_pred)
                sample_pga_pred = sample_pga_pred[: len(generator.pga[i])]
                final_len = len(sample_pga_pred)
                pga_pred += [sample_pga_pred]

                print(f"\n  Event {i} processing:")
                print(f"    reverse_index range: {start}:{end} ({end-start} targets)")
                print(f"    extracted shape: {pga_all[start:end].shape}")
                print(f"    after reshape: {sample_pga_pred.shape} ({original_len} targets)")
                print(f"    generator.pga[{i}] length: {len(generator.pga[i])}")
                print(f"    after trimming: {sample_pga_pred.shape} ({final_len} targets)")

                if i == 0:  # Show detailed breakdown for first event
                    print(f"    DETAILED FIRST EVENT BREAKDOWN:")
                    print(f"      Raw generator.pga[0] (true PGA coords): {len(generator.pga[0])} targets")
                    print(f"      Sample true PGA values: {np.array(generator.pga[0])[:3]}")
                    print(f"      Corresponding predictions (first 3 targets):")
                    for j in range(min(3, len(sample_pga_pred))):
                        print(f"        Target {j}: shape {sample_pga_pred[j].shape}")
                        print(f"          First mixture component MDN: {sample_pga_pred[j, 0, :]} (weight, mean, std)")

        else:
            samples_per_event = pga_all.shape[0] // len(data["waveforms"])
            for i in range(len(data["waveforms"])):
                start_idx = i * samples_per_event
                end_idx = (
                    (i + 1) * samples_per_event
                    if i < len(data["waveforms"]) - 1
                    else pga_all.shape[0]
                )
                event_pga = pga_all[start_idx:end_idx]
                pga_pred += [event_pga]

        print(f"\nFINAL PROCESSING SUMMARY:")
        print(f"  Total events processed: {len(pga_pred)}")
        for i, pred in enumerate(pga_pred):
            print(f"    Event {i}: {np.array(pred).shape} targets")
        print(f"="*60)

        return mag_pred, loc_pred, pga_pred

    else:
        predictions = model_predict(model, generator)

        if no_event_token:
            return ([], []) + (
                predictions if isinstance(predictions, tuple) else (predictions,)
            )
        else:
            return predictions


def calc_mag_stats_strict(mag_pred, event_metadata, key):
    """
    Follows TEAM's calc_mag_stats
    """

    mean_mag = np.sum(mag_pred[:, :, 0] * mag_pred[:, :, 1], axis=1)
    true_mag = event_metadata[key].values


    r2 = metrics.r2_score(true_mag, mean_mag)
    rmse = np.sqrt(metrics.mean_squared_error(true_mag, mean_mag))
    mae = metrics.mean_absolute_error(true_mag, mean_mag)

    return r2, rmse, mae


def calc_pga_stats_strict(pga_pred, pga_true):
    """
    Follows TEAM's calc_pga_stats.
    """
    print(f"\n" + "="*50)
    print(f"CALC_PGA_STATS_STRICT - DETAILED BREAKDOWN")
    print(f"="*50)

    if len(pga_pred) == 0:
        return np.nan, np.nan, np.nan

    print(f"INPUT ANALYSIS:")
    print(f"  pga_pred type: {type(pga_pred)}")
    print(f"  pga_pred length: {len(pga_pred)} events")
    print(f"  pga_true type: {type(pga_true)}")
    print(f"  pga_true length: {len(pga_true)} events")

    print(f"\nRAW PREDICTIONS (before concatenation):")
    for i in range(min(3, len(pga_pred))):
        pred_shape = np.array(pga_pred[i]).shape
        print(f"  Event {i}: shape {pred_shape}")
        if len(pred_shape) == 3:  # (n_targets, 5, 3)
            sample_pred = np.array(pga_pred[i])
            print(f"    Raw prediction sample [first target, first mixture component]:")
            print(f"      Mixture components: {sample_pred[0, 0, :]} (weight, mean, std)")

    print(f"\nRAW TRUE VALUES (before concatenation):")
    for i in range(min(3, len(pga_true))):
        true_shape = np.array(pga_true[i]).shape
        print(f"  Event {i}: shape {true_shape}")
        print(f"    Sample true values: {np.array(pga_true[i])[:5]}...")

    print(f"\nCONCATENATION STEP:")
    pga_pred = np.concatenate(pga_pred, axis=0)
    print(f"  After concatenation pga_pred shape: {pga_pred.shape}")
    print(f"  pga_pred breakdown: ({pga_pred.shape[0]} total_pga_predictions, {pga_pred.shape[1]} mixture_components, {pga_pred.shape[2]} MDN_params)")
    print(f"  Note: total_pga_predictions = sum of all targets across all events")

    print(f"\nCONCATENATED PREDICTIONS SAMPLE:")
    for i in range(min(5, pga_pred.shape[0])):
        print(f"  Target {i}: First mixture component MDN = {pga_pred[i, 0, :]} (weight, mean, std)")

    print(f"\nMEAN CALCULATION (TEAM's MDN logic):")
    print(f"  Formula: mean_pga = sum(weight * mean) across mixture components")
    print(f"  pga_pred[:, :, 0] = weights shape: {pga_pred[:, :, 0].shape}")
    print(f"  pga_pred[:, :, 1] = means shape: {pga_pred[:, :, 1].shape}")

    print(f"\nDETAILED MEAN CALCULATION (first 3 targets):")
    for i in range(min(3, pga_pred.shape[0])):
        weights = pga_pred[i, :, 0]  # 5 mixture components
        means = pga_pred[i, :, 1]    # 5 mixture components
        weighted_sum = np.sum(weights * means)
        print(f"  Target {i}:")
        print(f"    Weights: {weights}")
        print(f"    Means:   {means}")
        print(f"    Weighted sum: {weighted_sum:.6f}")

    mean_pga = np.sum(pga_pred[:, :, 0] * pga_pred[:, :, 1], axis=1)
    print(f"  Final mean_pga shape: {mean_pga.shape}")
    print(f"  mean_pga range: [{np.min(mean_pga):.6f}, {np.max(mean_pga):.6f}]")

    print(f"\nTRUE VALUES CONCATENATION:")
    pga_true = np.concatenate(pga_true, axis=0)
    print(f"  After concatenation pga_true shape: {pga_true.shape}")
    print(f"  pga_true range: [{np.min(pga_true):.6f}, {np.max(pga_true):.6f}]")
    print(f"  Sample true values: {pga_true[:10]}")

    print(f"\nMASKING STEP (remove NaN/Inf):")
    mask = ~np.logical_or(np.isnan(pga_true), np.isinf(pga_true))
    print(f"  Total values: {len(pga_true)}")
    print(f"  Valid values: {np.sum(mask)}")
    print(f"  Invalid values: {np.sum(~mask)}")

    if np.sum(~mask) > 0:
        invalid_indices = np.where(~mask)[0]
        print(f"  Invalid value indices: {invalid_indices[:10]}...")
        print(f"  Invalid values: {pga_true[~mask][:10]}")

    pga_true = pga_true[mask]
    mean_pga = mean_pga[mask]

    print(f"  After masking - pga_true shape: {pga_true.shape}")
    print(f"  After masking - mean_pga shape: {mean_pga.shape}")

    print(f"\nFINAL VALUE COMPARISON (first 10 pairs):")
    for i in range(min(10, len(pga_true))):
        print(f"  Pair {i}: true={pga_true[i]:.6f}, pred={mean_pga[i]:.6f}, diff={pga_true[i]-mean_pga[i]:.6f}")

    print(f"\nSTATISTICS CALCULATION:")
    r2 = metrics.r2_score(pga_true, mean_pga)
    rmse = np.sqrt(metrics.mean_squared_error(pga_true, mean_pga))
    mae = metrics.mean_absolute_error(pga_true, mean_pga)

    print(f"  R² = {r2:.6f}")
    print(f"  RMSE = {rmse:.6f}")
    print(f"  MAE = {mae:.6f}")
    print(f"="*50)
    print(f"CALC_PGA_STATS_STRICT END")
    print(f"="*50)
    return r2, rmse, mae


def calc_loc_stats_strict(loc_pred, event_metadata, pos_offset):
    """
    Follows TEAM's calc_loc_stats
    """
    coord_keys = util.detect_location_keys(event_metadata.columns)

    true_coords = event_metadata[coord_keys].values
    mean_coords = np.sum(loc_pred[:, :, :1] * loc_pred[:, :, 1:4], axis=1)


    mean_coords *= 100
    mean_coords[:, :2] /= util.D2KM
    mean_coords[:, 0] += pos_offset[0]
    mean_coords[:, 1] += pos_offset[1]


    dist_epi = np.zeros(len(mean_coords))
    dist_hypo = np.zeros(len(mean_coords))

    for i, (pred_coord, true_coord) in enumerate(zip(mean_coords, true_coords)):
        dist_epi[i] = geodesic(pred_coord[:2], true_coord[:2]).km
        dist_hypo[i] = np.sqrt(dist_epi[i] ** 2 + (pred_coord[2] - true_coord[2]) ** 2)

    rmse_epi = np.sqrt(np.mean(dist_epi**2))
    mae_epi = np.mean(np.abs(dist_epi))
    rmse_hypo = np.sqrt(np.mean(dist_hypo**2))
    mae_hypo = np.mean(dist_hypo)

    return rmse_hypo, mae_hypo, rmse_epi, mae_epi


def calculate_warning_times_strict(config, model, data, event_metadata, batch_size,
                                   sampling_rate=100, times=None, alpha=(0.3, 0.4, 0.5, 0.6, 0.7),
                                   use_multiprocessing=True, no_event_token=False, dataset_id=None):
    """
    Calculate when warnings would be issued.
    """
    print("\n" + "="*60)
    print("CALCULATE_WARNING_TIMES_STRICT START")
    print("="*60)

    import h5py

    training_params = config['training_params']

    if dataset_id is not None:
        generator_params = training_params.get('generator_params', [training_params.copy()])[dataset_id]
    else:
        generator_params = training_params.get('generator_params', [training_params.copy()])[0]

    if times is None:
        times = np.arange(0.5, 25, 0.2)

    alpha = np.array(alpha)

    n_pga_targets = config['model_params'].get('n_pga_targets', 0)
    max_stations = config['model_params']['max_stations']

    # Modify generator params for warning time eval
    generator_params['magnitude_resampling'] = 1
    generator_params['batch_size'] = batch_size
    generator_params['transform_target_only'] = generator_params.get('transform_target_only', True)
    generator_params['upsample_high_station_events'] = None

    if isinstance(training_params['data_path'], list):
        data_path = training_params['data_path'][dataset_id] if dataset_id is not None else training_params['data_path'][0]
    else:
        data_path = training_params['data_path']

    f = h5py.File(data_path, 'r')
    g_data = f['data']
    thresholds = f['metadata']['pga_thresholds'][()]
    time_before = f['metadata']['time_before'][()]

    print(f"Thresholds: {thresholds}")
    print(f"Time before: {time_before}")

    blacklist_set = None
    station_blacklist = generator_params.get('station_blacklist', None)
    if station_blacklist is not None:
        if isinstance(station_blacklist, str):
            with open(station_blacklist) as fh:
                codes = [ln.strip() for ln in fh if ln.strip() and not ln.strip().startswith('#')]
            blacklist_set = set(codes)
        else:
            blacklist_set = set(station_blacklist)
        print(f"[warning_times] Station blacklist: {len(blacklist_set)} stations")

    event_key = '#EventID'  # default fallback
    for candidate in ['KiK_File', '#EventID', 'EVENT', 'event_id']:
        if candidate in event_metadata.columns:
            event_key = candidate
            break

    full_predictions = []
    coord_keys = util.detect_location_keys(event_metadata.columns)

    for i, _ in tqdm(enumerate(event_metadata.iterrows()), total=len(event_metadata)):
        event = event_metadata.iloc[i]
        event_metadata_tmp = event_metadata.iloc[i:i+1]
        data_tmp = {key: val[i:i+1] for key, val in data.items()}

        generator_params['translate'] = False
        generator = util.PreloadedEventGenerator(
            data=data_tmp,
            event_metadata=event_metadata_tmp,
            coords_target=True,
            cutout=(0, 3000),
            pga_targets=n_pga_targets,
            max_stations=max_stations,
            sampling_rate=sampling_rate,
            select_first=True,
            shuffle=False,
            pga_mode=True,
            **generator_params
        )

        cutout_generator = util.CutoutGenerator(generator, times, sampling_rate=sampling_rate)

        predictions = model_predict(model, cutout_generator)
        if no_event_token:
            pga_pred = predictions
        else:
            pga_pred = predictions[2]

        pga_pred = pga_pred.reshape((len(times), -1) + pga_pred.shape[2:])
        pga_pred = pga_pred[:, :len(generator.pga[0])]

        # Calculate warning times
        pga_times_pre = np.zeros((pga_pred.shape[1], thresholds.shape[0], alpha.shape[0]), dtype=int)

        for j, log_level in enumerate(np.log10(thresholds * 9.81)):
            prob = np.sum(
                pga_pred[:, :, :, 0] * (1 - norm.cdf((log_level - pga_pred[:, :, :, 1]) / pga_pred[:, :, :, 2])),
                axis=-1)
            prob = prob.reshape(prob.shape + (1,))
            exceedance = prob > alpha
            exceedance = np.pad(exceedance, ((1, 0), (0, 0), (0, 0)), mode='constant')
            pga_times_pre[:, j] = np.argmax(exceedance, axis=0)

        pga_times_pre -= 1
        pga_times_pred = np.zeros_like(pga_times_pre, dtype=float)
        pga_times_pred[pga_times_pre == -1] = np.nan
        pga_times_pred[pga_times_pre > -1] = times[pga_times_pre[pga_times_pre > -1]]

        # Get true warning times
        g_event = g_data[str(event[event_key])]
        pga_times_true_pre = g_event['pga_times'][()]
        coords = g_event['coords'][()]

        if blacklist_set is not None and 'stations' in g_event:
            stations_arr = g_event['stations'][...]
            station_codes = [s.decode() if isinstance(s, bytes) else s for s in stations_arr]
            keep_mask = np.array([c not in blacklist_set for c in station_codes], dtype=bool)
            if not keep_mask.all():
                pga_times_true_pre = pga_times_true_pre[keep_mask]
                coords = coords[keep_mask]

        pga_times_true = np.zeros_like(pga_times_true_pre, dtype=float)
        pga_times_true[pga_times_true_pre == 0] = np.nan
        pga_times_true[pga_times_true_pre != 0] = pga_times_true_pre[pga_times_true_pre != 0] / sampling_rate - time_before

        coords_event = event[coord_keys]

        dist = np.zeros(coords.shape[0])
        for j, station_coords in enumerate(coords):
            dist[j] = geodesic(station_coords[:2], coords_event[:2]).km
        dist = np.sqrt(dist ** 2 + coords_event.iloc[2] ** 2)

        full_predictions += [(pga_times_pred, pga_times_true, dist)]

    f.close()
    print("CALCULATE_WARNING_TIMES_STRICT END")
    print("="*60)
    return full_predictions


def main():
    """
    Main evaluation, following TEAM's workflow
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment_path", type=str, required=True)
    parser.add_argument("--weight_file", type=str)
    parser.add_argument("--times", type=str, default="0.5,1,2,4,8,16,25")
    parser.add_argument("--max_stations", type=int)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--pga", action="store_true")
    parser.add_argument("--n_pga_targets", type=int)
    parser.add_argument("--ensemble_member", action="store_true")
    parser.add_argument("--loss_limit", type=float)
    parser.add_argument("--no_multiprocessing", action="store_true")

    parser.add_argument("--head_times", action="store_true",
                        help="Evaluate warning times")
    parser.add_argument("--blind_time", type=float, default=0.5,
                        help="Time of first evaluation after first P arrival")
    parser.add_argument("--alpha", type=str, default="0.3,0.4,0.5,0.6,0.7",
                        help="Probability thresholds alpha for warning times")
    parser.add_argument("--additional_data", type=str,
                        help="Additional data set to use for evaluation")
    parser.add_argument("--dataset_id", type=int,
                        help="ID of dataset to evaluate on, in case of joint training")
    parser.add_argument("--wait_file", type=str,
                        help="Wait for this file to exist before starting evaluation")

    parser.add_argument("--minimal", action="store_true")
    parser.add_argument("--limit_eval", type=int, default=None,
                        help="Limit number of events for evaluation AFTER split")
    parser.add_argument("--use_flexible_models", action="store_true",
                        help="Use flexible model architecture (required if trained with --use_flexible_models)")

    args = parser.parse_args()

    if args.wait_file is not None:
        util.wait_for_file(args.wait_file)

    print("\n" + "=" * 80)
    print("EVALUATION")
    print("=" * 80)
    print(f"Experiment: {args.experiment_path}")
    print(f"PGA mode: {args.pga}")
    print(f"Test set: {args.test}")
    print(f"Minimal: {args.minimal}")

    times = [float(x) for x in args.times.split(",")]
    print(f"Times: {times}")

    config = json.load(open(os.path.join(args.experiment_path, "config.json"), "r"))
    training_params = config["training_params"]


    if (args.dataset_id is None) and (isinstance(training_params['data_path'], list) and
                                      len(training_params['data_path']) > 1):
        raise ValueError('dataset_id needs to be set for experiments with multiple input data sets.')
    if (args.dataset_id is not None) and not (isinstance(training_params['data_path'], list) and
                                              len(training_params['data_path']) > 1):
        raise ValueError('dataset_id may only be set for experiments with multiple input data sets.')

    if args.dataset_id is not None:
        generator_params = training_params.get('generator_params', [training_params.copy()])[args.dataset_id]
        data_path = training_params['data_path'][args.dataset_id]
        n_datasets = len(training_params['data_path'])
    else:
        generator_params = training_params.get('generator_params', [training_params.copy()])[0]
        if isinstance(training_params['data_path'], list):
            data_path = training_params['data_path'][0]
            n_datasets = len(training_params['data_path'])
        else:
            data_path = training_params['data_path']
            n_datasets = 1

    key = generator_params.get("key", "MA")
    pos_offset = generator_params.get("pos_offset", (-21, -69))
    pga_key = generator_params.get("pga_key", "pga")
    no_event_token = config["model_params"].get("no_event_token", False)

    print(f"  data_path: {data_path}")
    print(f"  n_datasets: {n_datasets}")
    print(f"  key: {key}")
    print(f"  pos_offset: {pos_offset}")
    print(f"  pga_key: {pga_key}")
    print(f"  no_event_token: {no_event_token}")

    if args.blind_time != 0.5:
        suffix = f'_blind{args.blind_time:.1f}'
    else:
        suffix = ''

    if args.dataset_id is not None:
        suffix += f'_{args.dataset_id}'

    if args.test:
        output_dir = os.path.join(args.experiment_path, f'evaluation{suffix}', 'test')
        test_set = True
    else:
        output_dir = os.path.join(args.experiment_path, f'evaluation{suffix}', 'dev')
        test_set = False

    if not os.path.isdir(os.path.join(args.experiment_path, f'evaluation{suffix}')):
        os.mkdir(os.path.join(args.experiment_path, f'evaluation{suffix}'))
    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)

    log_path = os.path.join(output_dir, "evaluate.txt")
    tee = Tee(log_path)

    print(f"Output: {output_dir}")
    print(f"Log: {log_path}")

    custom_split = generator_params.get("custom_split", None)

    event_metadata, data, metadata = loader.load_events(
        data_path,
        parts=(False, not test_set, test_set),
        shuffle_train_dev=generator_params.get("shuffle_train_dev", False),
        custom_split=custom_split,
        limit=None,  # Don't use training limit for evaluation
        station_blacklist=generator_params.get("station_blacklist", None),
        event_blacklist=generator_params.get("event_blacklist", None),
        force_train_events=generator_params.get("force_train_events", None),
    )

    if args.additional_data:
        print('Loading additional data')
        event_metadata_add, data_add, _ = loader.load_events(
            args.additional_data,
            parts=(True, True, True),
            min_mag=generator_params.get('min_mag', None),
            mag_key=generator_params.get('key', 'MA'),
            overwrite_sampling_rate=training_params.get('overwrite_sampling_rate', None),
            station_blacklist=generator_params.get("station_blacklist", None),
        event_blacklist=generator_params.get("event_blacklist", None),
        )
        event_metadata = pd.concat([event_metadata, event_metadata_add])
        for t_key in data.keys():
            if t_key in data_add:
                data[t_key] += data_add[t_key]

    original_len = len(event_metadata)

    eval_limit = None
    if args.limit_eval is not None:
        eval_limit = args.limit_eval
        limit_source = "--limit_eval"
    elif args.minimal:
        eval_limit = 50
        limit_source = "--minimal"

    if eval_limit is not None:
        if original_len > eval_limit:
            event_metadata = event_metadata.iloc[:eval_limit]
            for key in list(data.keys()):
                value = data[key]
                if isinstance(value, list) and len(value) == original_len:
                    data[key] = value[:eval_limit]


    if len(event_metadata) > 0:
        time_col = next((c for c in ['Time', 'origin_time'] if c in event_metadata.columns), None)
        loc_col = next((c for c in ['EventLocationName'] if c in event_metadata.columns), None)
        first = event_metadata.iloc[0]
    else:
        return


    if pga_key in data:
        pga_true = data[pga_key]
    else:
        pga_true = None

    if "max_stations" not in config["model_params"]:
        config["model_params"]["max_stations"] = data["waveforms"][0].shape[1]
    if args.max_stations is not None:
        config["model_params"]["max_stations"] = args.max_stations


    ensemble = config.get("ensemble", 1)

    if ensemble > 1 and not args.ensemble_member:
        model = EnsembleEvaluateModel(config, loss_limit=args.loss_limit)
        model.load_weights(args.experiment_path)
    else:
        model = load_pytorch_model_debug(
            config, args.experiment_path, args.weight_file, n_datasets, data,
            use_flexible_models=args.use_flexible_models,
        )

    mag_stats = []
    loc_stats = []
    pga_stats = []
    mag_pred_full = []
    loc_pred_full = []
    pga_pred_full = []

    print(f"\n" + "=" * 60)
    print("STARTING EVALUATION LOOP")
    print("=" * 60)

    for time_idx, time in enumerate(times):
        print(f"\n>>> TIME: {time}s ({time_idx+1}/{len(times)})")
        print("-" * 50)

        pred = predict_at_time_strict(
            model,
            time,
            data,
            event_metadata,
            config=config,
            batch_size=args.batch_size,
            pga=args.pga,
            use_multiprocessing=not args.no_multiprocessing,
            no_event_token=no_event_token,
            sampling_rate=metadata["sampling_rate"],
            dataset_id=args.dataset_id,
        )

        mag_pred = pred[0]
        loc_pred = pred[1]
        if args.pga:
            pga_pred = pred[2]
        else:
            pga_pred = []

        print(f"PREDICTION RESULTS:")
        if hasattr(mag_pred, "shape"):
            print(f"  mag_pred: {mag_pred.shape}")
        else:
            print(f"  mag_pred: {len(mag_pred)} items")
        if hasattr(loc_pred, "shape"):
            print(f"  loc_pred: {loc_pred.shape}")
        else:
            print(f"  loc_pred: {len(loc_pred)} items")
        print(f"  pga_pred: {len(pga_pred)} events")

        mag_pred_full += [mag_pred]
        loc_pred_full += [loc_pred]
        pga_pred_full += [pga_pred]

        if not no_event_token:
            print("CALCULATING STATISTICS...")
            mag_stats += [calc_mag_stats_strict(mag_pred, event_metadata, key)]
            loc_stats += [calc_loc_stats_strict(loc_pred, event_metadata, pos_offset)]
            pga_stats += [calc_pga_stats_strict(pga_pred, pga_true)]


        if no_event_token and args.pga and pga_true is not None:
            print("CALCULATING PGA STATISTICS FOR THIS TIME POINT...")
            pga_stats += [calc_pga_stats_strict(pga_pred, pga_true)]




    print(f"\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)

    results = {
        "times": times,
        "mag_stats": np.array(mag_stats).tolist() if mag_stats else [],
        "loc_stats": np.array(loc_stats).tolist() if loc_stats else [],
        "pga_stats": np.array(pga_stats).tolist() if pga_stats else [],
    }

    print(f"FINAL RESULTS:")
    print(f"  Times: {len(results['times'])}")
    print(f"  Mag stats: {len(results['mag_stats'])}")
    print(f"  Loc stats: {len(results['loc_stats'])}")
    print(f"  PGA stats: {len(results['pga_stats'])}")

    with open(os.path.join(output_dir, "stats.json"), "w") as stats_file:
        json.dump(results, stats_file, indent=4)

    # Warning times calculation
    if args.head_times:
        print("\n" + "="*60)
        print("CALCULATING WARNING TIMES")
        print("="*60)

        times_pga = np.arange(args.blind_time, 25, 0.2)
        alpha = [float(x) for x in args.alpha.split(',')]

        warning_time_information = calculate_warning_times_strict(
            config, model, data, event_metadata,
            times=times_pga,
            alpha=alpha,
            batch_size=args.batch_size,
            use_multiprocessing=not args.no_multiprocessing,
            no_event_token=no_event_token,
            dataset_id=args.dataset_id
        )
    else:
        warning_time_information = None
        alpha = None

    mag_pred_full = (
        np.array(mag_pred_full)
        if mag_pred_full and hasattr(mag_pred_full[0], "shape")
        else []
    )
    loc_pred_full = (
        np.array(loc_pred_full)
        if loc_pred_full and hasattr(loc_pred_full[0], "shape")
        else []
    )

    # Save with warning times
    with open(os.path.join(output_dir, "predictions.pkl"), "wb") as pred_file:
        pickle.dump(
            (times, mag_pred_full, loc_pred_full, pga_pred_full, warning_time_information, alpha), pred_file
        )

    if pga_true is not None:
        with open(os.path.join(output_dir, "pga_true.pkl"), "wb") as f:
            pickle.dump(pga_true, f)

    print(f"\n" + "=" * 80)
    print("EVALUATION COMPLETED")
    print("=" * 80)
    print(f"All results saved to: {output_dir}")
    print(f"Log saved to: {log_path}")

    tee.close()


if __name__ == "__main__":
    main()
