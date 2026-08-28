# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
# This file follows the structure of TEAM's util.py.
#
import h5py
import numpy as np
import pandas as pd
import os
import warnings
import time
from tqdm import tqdm
from scipy.stats import norm

import torch
from torch.utils.data import Dataset

# warnings.simplefilter("ignore", UserWarning)

D2KM = 111.19492664455874


class DataGenerator(Dataset):

    def __init__(
        self,
        X,
        y,
        batch_size=32,
        cutout=None,
        sliding_window=False,
        windowlen=3000,
        shuffle=True,
        label_smoothing=False,
        oversample=1,
    ):
        self.batch_size = batch_size
        self.y = y
        self.dist = None
        self.X = X
        self.cutout = cutout
        self.sliding_window = sliding_window  # If true, selects sliding windows instead of cutout. Uses cutout as values for end of window.
        self.windowlen = windowlen  # Length of window for sliding window
        assert self.X.shape[0] == self.y.shape[0]
        self.shuffle = shuffle
        self.oversample = oversample
        self.indexes = np.arange(self.X.shape[0])

        self.label_smoothing = label_smoothing
        self.last_cutout = None  # Track last cutout value for diagnostics
        self.on_epoch_end()

    def __len__(self):
        num_batches = int(np.floor(self.oversample * self.X.shape[0] / self.batch_size))
        return max(1, num_batches) if self.X.shape[0] > 0 else 0

    def __getitem__(self, index):
        indexes = self.indexes[index * self.batch_size : (index + 1) * self.batch_size]
        X = self.X[
            indexes, :
        ].copy()  # Make copy to avoid modifying original (numpy uses copy())
        y = self.y[indexes].copy()

        if self.cutout:
            if self.sliding_window:  # : sliding-window mode is unused by the shipped configs
                windowlen = self.windowlen
                window_end = np.random.randint(
                    max(windowlen, self.cutout[0]), min(X.shape[1], self.cutout[1]) + 1
                )
                X = X[:, window_end - windowlen : window_end]
            else:
                random_cutout = np.random.randint(*self.cutout)
                X[:, random_cutout:] = 0
                self.last_cutout = random_cutout
                print(f"Cutout at {random_cutout} samples")
        if self.label_smoothing:
            y += (y > 4) * np.random.randn(y.shape[0]).reshape(y.shape) * (y - 4) * 0.05

        return X, y

    def on_epoch_end(self):
        self.indexes = np.repeat(np.arange(self.X.shape[0]), self.oversample)
        if self.shuffle:

            np.random.shuffle(self.indexes)


class PreloadedEventGenerator(Dataset):
    """
    PyTorch version of TEAM PreloadedEventGenerator
    Handles multi-station events with complex data augmentation
    """

    def __init__(
        self,
        data,
        event_metadata,
        key="MA",
        batch_size=32,
        cutout=None,
        sliding_window=False,
        windowlen=3000,
        shuffle=True,
        coords_target=True,
        oversample=1,
        pos_offset=(-21, -69),
        label_smoothing=False,
        station_blinding=False,
        magnitude_resampling=3,
        pga_targets=None,
        adjust_mean=True,
        transform_target_only=False,
        max_stations=None,
        trigger_based=None,
        min_upsample_magnitude=2,
        disable_station_foreshadowing=False,
        selection_skew=None,
        pga_from_inactive=False,
        integrate=False,
        sampling_rate=100.0,
        select_first=False,
        fake_borehole=False,
        scale_metadata=True,
        pga_key="pga",
        pga_mode=False,
        p_pick_limit=5000,
        coord_keys=None,
        upsample_high_station_events=None,
        no_event_token=False,
        pga_selection_skew=None,
        translate=False,
        **kwargs,
    ):
        if kwargs:
            print(f'Unused parameters: {", ".join(kwargs.keys())}')

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.waveforms = data["waveforms"]
        self.metadata = data["coords"]
        self.event_metadata = event_metadata

        if pga_key in data:
            self.pga = data[pga_key]
        else:
            print("Found no PGA values")
            self.pga = [np.zeros(x.shape[0]) for x in self.waveforms]

        self.key = key
        self.cutout = cutout
        self.sliding_window = sliding_window
        self.windowlen = windowlen
        self.coords_target = coords_target
        self.oversample = oversample
        self.pos_offset = pos_offset
        self.label_smoothing = label_smoothing
        self.station_blinding = station_blinding
        self.magnitude_resampling = magnitude_resampling
        self.pga_targets = pga_targets
        self.adjust_mean = adjust_mean
        self.transform_target_only = transform_target_only

        if max_stations is None:
            max_stations = max([x.shape[0] for x in self.waveforms])
        self.max_stations = max_stations

        self.trigger_based = trigger_based
        self.disable_station_foreshadowing = disable_station_foreshadowing
        self.selection_skew = selection_skew
        self.pga_from_inactive = pga_from_inactive
        self.pga_selection_skew = pga_selection_skew
        self.integrate = integrate
        self.sampling_rate = sampling_rate
        self.select_first = select_first
        self.fake_borehole = fake_borehole
        self.scale_metadata = scale_metadata
        self.upsample_high_station_events = upsample_high_station_events
        self.no_event_token = no_event_token
        self.translate = translate

        if "p_picks" in data:
            self.triggers = data["p_picks"]
        else:
            print("Found no picks")
            self.triggers = [np.zeros(x.shape[0]) for x in self.waveforms]

        self.pga_mode = pga_mode
        self.p_pick_limit = p_pick_limit

        self.base_indexes = np.arange(len(self.waveforms))
        self.reverse_index = None

        self._dataset_expansion_log = []
        self._dataset_expansion_log.append(("Original events", len(self.waveforms)))

        if magnitude_resampling > 1:
            magnitude = self.event_metadata[key].values
            for i in np.arange(min_upsample_magnitude, 9):
                ind = np.where(np.logical_and(i < magnitude, magnitude <= i + 1))[0]
                self.base_indexes = np.concatenate(
                    (
                        self.base_indexes,
                        np.repeat(ind, int(magnitude_resampling ** (i - 1) - 1)),
                    )
                )
            self._dataset_expansion_log.append(
                ("After magnitude_resampling", len(self.base_indexes))
            )

        if self.upsample_high_station_events is not None:
            new_indexes = []
            for ind in self.base_indexes:
                n_stations = self.waveforms[ind].shape[0]
                new_indexes += [
                    ind
                    for _ in range(n_stations // self.upsample_high_station_events + 1)
                ]
            self.base_indexes = np.array(new_indexes)
            self._dataset_expansion_log.append(
                ("After upsample_high_station_events", len(self.base_indexes))
            )

        if pga_mode:
            if not self.pga_targets or self.pga_targets <= 0:
                raise ValueError("pga_mode=True requires pga_targets > 0")
            new_base_indexes = []
            self.reverse_index = []
            c = 0
            for idx in self.base_indexes:
                num_samples = (len(self.pga[idx]) - 1) // self.pga_targets + 1
                new_base_indexes += [(idx, i) for i in range(num_samples)]
                self.reverse_index += [c]
                c += num_samples
            self.reverse_index += [c]
            self.base_indexes = new_base_indexes
            self._dataset_expansion_log.append(
                ("After pga_mode expansion", len(self.base_indexes))
            )

        if coord_keys is None:
            self.coord_keys = detect_location_keys(event_metadata.columns)
        else:
            self.coord_keys = coord_keys

        self.indexes = np.arange(len(self.waveforms))


        self.on_epoch_end()

        self._dataset_expansion_log.append(
            ("After on_epoch_end (with oversample)", len(self.indexes))
        )

    def write_dataset_expansion_log(self, filepath, split_name="train"):
        """Write dataset expansion statistics to losses.txt for debugging"""
        with open(filepath, "a") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"Generator Dataset Expansion - {split_name.upper()}\n")
            f.write(f"{'='*60}\n")
            for stage_name, count in self._dataset_expansion_log:
                f.write(f"  {stage_name}: {count}\n")
            f.write(f"  Samples per epoch: {len(self)}\n")
            f.write(f"  Batch size: {self.batch_size}\n")
            f.write(f"  Batches per epoch: {len(self)}\n")

    def __len__(self):
        return int(np.ceil(self.indexes.shape[0] / self.batch_size))

    def __getitem__(self, index):
        indexes = self.indexes[index * self.batch_size : (index + 1) * self.batch_size]
        true_batch_size = len(indexes)
        if self.pga_mode:
            pga_indexes = [x[1] for x in indexes]
            indexes = [x[0] for x in indexes]

        waveforms = np.zeros(
            (true_batch_size, self.max_stations) + self.waveforms[0].shape[1:]
        )
        true_max_stations_in_batch = max(
            max([self.metadata[idx].shape[0] for idx in indexes]), self.max_stations
        )
        metadata = np.zeros(
            (true_batch_size, true_max_stations_in_batch) + self.metadata[0].shape[1:]
        )
        pga = np.zeros((true_batch_size, true_max_stations_in_batch))
        full_p_picks = np.zeros((true_batch_size, true_max_stations_in_batch))
        p_picks = np.zeros((true_batch_size, self.max_stations))
        reverse_selections = []

        for i, idx in enumerate(indexes):
            if len(self.waveforms[idx]) <= self.max_stations:
                waveforms[i, : len(self.waveforms[idx])] = self.waveforms[idx]
                metadata[i, : len(self.metadata[idx])] = self.metadata[idx]
                pga[i, : len(self.pga[idx])] = self.pga[idx]
                p_picks[i, : len(self.triggers[idx])] = self.triggers[idx]
                reverse_selections += [[]]
            else:
                if self.selection_skew is None:
                    selection = np.arange(0, len(self.waveforms[idx]))
                    np.random.shuffle(selection)
                else:
                    tmp_p_picks = self.triggers[idx].copy()
                    # logical_or is used here (correct); tested both, no performance difference
                    mask = np.logical_or(
                        tmp_p_picks <= 0, tmp_p_picks > self.p_pick_limit
                    )
                    tmp_p_picks[mask] = min(np.max(tmp_p_picks), self.p_pick_limit)
                    coeffs = np.exp(-tmp_p_picks / self.selection_skew)
                    coeffs *= np.random.random(coeffs.shape)
                    coeffs[self.triggers[idx] == 0] = 0
                    coeffs[self.triggers[idx] > self.waveforms[0].shape[1]] = 0
                    selection = np.argsort(-coeffs)

                if self.select_first:
                    selection = np.argsort(self.triggers[idx])

                metadata[i, : len(selection)] = self.metadata[idx][selection]
                pga[i, : len(selection)] = self.pga[idx][selection]
                full_p_picks[i, : len(selection)] = self.triggers[idx][selection]

                tmp_reverse_selection = [0 for _ in selection]
                for j, s in enumerate(selection):
                    tmp_reverse_selection[s] = j
                reverse_selections += [tmp_reverse_selection]

                selection = selection[: self.max_stations]
                waveforms[i] = self.waveforms[idx][selection]
                p_picks[i] = self.triggers[idx][selection]

        magnitude = self.event_metadata.iloc[indexes][self.key].values.copy()

        target = None
        if self.coords_target:
            target = self.event_metadata.iloc[indexes][self.coord_keys].values

        org_waveform_length = waveforms.shape[2]
        if self.cutout:
            if self.sliding_window:
                windowlen = self.windowlen
                window_end = np.random.randint(
                    max(windowlen, self.cutout[0]),
                    min(waveforms.shape[2], self.cutout[1]) + 1,
                )
                waveforms = waveforms[:, :, window_end - windowlen : window_end]

                cutout = window_end
                if self.adjust_mean:
                    waveforms -= np.mean(waveforms, axis=2, keepdims=True)
            else:
                cutout = np.random.randint(*self.cutout)
                if self.adjust_mean:
                    waveforms -= np.mean(
                        waveforms[:, :, : cutout + 1], axis=2, keepdims=True
                    )
                waveforms[:, :, cutout:] = 0
        else:
            cutout = waveforms.shape[2]

        if self.trigger_based:
            p_picks[p_picks <= 0] = (
                org_waveform_length  # Ensure that stations without P picks do not show data
            )
            waveforms[cutout < p_picks, :, :] = 0

        if self.integrate:
            waveforms = np.cumsum(waveforms, axis=2) / self.sampling_rate

        magnitude = np.expand_dims(np.expand_dims(magnitude, axis=-1), axis=-1)
        if self.coords_target:
            metadata, target = self.location_transformation(metadata, target)
        else:
            metadata = self.location_transformation(metadata)

        if self.label_smoothing:
            magnitude += (
                (magnitude > 4)
                * np.random.randn(magnitude.shape[0]).reshape(magnitude.shape)
                * (magnitude - 4)
                * 0.05
            )

        if not self.pga_from_inactive and not self.pga_mode:
            metadata = metadata[:, : self.max_stations]
            pga = pga[:, : self.max_stations]

        if self.pga_targets:
            pga_values = np.zeros((true_batch_size, self.pga_targets))
            pga_targets = np.zeros((true_batch_size, self.pga_targets, 3))
            if self.pga_mode:
                for i in range(waveforms.shape[0]):
                    pga_index = pga_indexes[i]
                    if len(reverse_selections[i]) > 0:
                        sorted_pga = pga[i, reverse_selections[i]]
                        sorted_metadata = metadata[i, reverse_selections[i]]
                    else:
                        sorted_pga = pga[i]
                        sorted_metadata = metadata[i]
                    pga_values_pre = sorted_pga[
                        pga_index
                        * self.pga_targets : (pga_index + 1)
                        * self.pga_targets
                    ]
                    pga_values[i, : len(pga_values_pre)] = pga_values_pre
                    pga_targets_pre = sorted_metadata[
                        pga_index
                        * self.pga_targets : (pga_index + 1)
                        * self.pga_targets,
                        :,
                    ]
                    if pga_targets_pre.shape[-1] == 4:
                        pga_targets_pre = pga_targets_pre[:, (0, 1, 3)]
                    pga_targets[i, : len(pga_targets_pre), :] = pga_targets_pre
            else:
                pga[np.logical_or(np.isnan(pga), np.isinf(pga))] = (
                    0  # Ensure only legal PGA values are selected
                )
                for i in range(waveforms.shape[0]):
                    active = np.where(pga[i] != 0)[0]
                    if len(active) == 0:
                        raise ValueError(f"Found event without PGA idx={indexes[i]}")
                    while len(active) < self.pga_targets:
                        active = np.repeat(active, 2)
                    if self.pga_selection_skew is not None:
                        active_p_picks = full_p_picks[i, active]
                        # logical_or is used here (correct); tested both, no performance difference
                        mask = np.logical_or(
                            active_p_picks <= 0, active_p_picks > self.p_pick_limit
                        )
                        active_p_picks[mask] = min(
                            np.max(active_p_picks), self.p_pick_limit
                        )
                        coeffs = np.exp(-active_p_picks / self.pga_selection_skew)
                        coeffs *= np.random.random(coeffs.shape)
                        active = active[np.argsort(-coeffs)]
                    else:
                        np.random.shuffle(active)

                    samples = active[: self.pga_targets]
                    if metadata.shape[-1] == 3:
                        pga_targets[i] = metadata[i, samples, :]
                    else:
                        full_targets = metadata[i, samples]
                        pga_targets[i] = full_targets[:, (0, 1, 3)]
                    pga_values[i] = pga[i, samples]
            pga_values = pga_values.reshape((true_batch_size, self.pga_targets, 1, 1))

        metadata = metadata[:, : self.max_stations]

        if self.station_blinding:
            mask = np.zeros(waveforms.shape[:2], dtype=bool)

            for i in range(waveforms.shape[0]):
                active = np.where((waveforms[i] != 0).any(axis=(1, 2)))[0]
                if len(active) == 0:
                    active = np.zeros(1, dtype=int)
                blind_length = np.random.randint(0, len(active))
                np.random.shuffle(active)
                blind = active[:blind_length]
                mask[i, blind] = True

            waveforms[mask] = 0
            metadata[mask] = 0

        stations_without_trigger = (metadata != 0).any(axis=2) & (waveforms == 0).all(
            axis=(2, 3)
        )
        if self.disable_station_foreshadowing:
            metadata[stations_without_trigger] = 0
        else:
            waveforms[stations_without_trigger, 0, 0] += 1e-9

        mask = np.logical_and(
            (metadata == 0).all(axis=(1, 2)), (waveforms == 0).all(axis=(1, 2, 3))
        )
        waveforms[mask, 0, 0, 0] = 1e-9
        metadata[mask, 0, 0] = 1e-9

        if self.fake_borehole and waveforms.shape[3] == 3:
            waveforms = np.concatenate([np.zeros_like(waveforms), waveforms], axis=3)
            metadata_new = np.zeros(metadata.shape[:-1] + (4,))
            metadata_new[:, :, 0] = metadata[:, :, 0]
            metadata_new[:, :, 1] = metadata[:, :, 1]
            metadata_new[:, :, 3] = metadata[:, :, 2]
            metadata = metadata_new

        inputs = [waveforms, metadata]
        outputs = []
        if not self.no_event_token:
            outputs += [magnitude]

            if self.coords_target:
                target = np.expand_dims(target, axis=-1)
                outputs += [target]

        if self.pga_targets:
            inputs += [pga_targets]
            outputs += [pga_values]

        return inputs, outputs

    def on_epoch_end(self):
        self.indexes = np.repeat(self.base_indexes.copy(), self.oversample, axis=0)
        if self.shuffle:

            np.random.shuffle(self.indexes)

    def location_transformation(self, metadata, target=None):
        transform_target_only = self.transform_target_only
        metadata = metadata.copy()

        metadata_old = metadata
        metadata = metadata.copy()
        mask = (metadata == 0).all(axis=2)
        if target is not None:
            target = np.array(target, copy=True)

            target[:, 0] -= self.pos_offset[0]
            target[:, 1] -= self.pos_offset[1]
        metadata[:, :, 0] -= self.pos_offset[0]
        metadata[:, :, 1] -= self.pos_offset[1]

        if self.scale_metadata:
            metadata[:, :, :2] *= D2KM
        if target is not None:
            target[:, :2] *= D2KM

        metadata[mask] = 0

        if self.scale_metadata:
            metadata /= 100
        if target is not None:
            target /= 100

        if transform_target_only:
            metadata = metadata_old

        if target is None:
            return metadata
        else:
            return metadata, target


def detect_location_keys(columns):
    """Detect latitude, longitude, and depth column names from DataFrame columns"""
    candidates = [
        ["LAT", "Latitude(°)", "Latitude", "latitude"],
        ["LON", "Longitude(°)", "Longitude", "longitude"],
        ["DEPTH", "JMA_Depth(km)", "Depth(km)", "Depth/Km", "depth_km"],
    ]

    coord_keys = []
    for keyset in candidates:
        for key in keyset:
            if key in columns:
                coord_keys += [key]
                break

    if len(coord_keys) != len(candidates):
        raise ValueError("Unknown location key format")

    return coord_keys


class CutoutGenerator:
    def __init__(self, generator, times, sampling_rate):
        self.generator = generator
        self.times = times
        self.sampling_rate = sampling_rate
        self.indexes = None
        self.on_epoch_end()

    def __len__(self):
        return len(self.generator) * len(self.times)

    def __getitem__(self, index):
        time, batch_id = self.indexes[index]
        cutout = int(self.sampling_rate * (time + 5))
        self.generator.cutout = (cutout, cutout + 1)
        return self.generator[batch_id]

    def on_epoch_end(self):
        self.indexes = []
        for time in self.times:
            self.indexes += [(time, i) for i in range(len(self.generator))]


class JointGenerator:
    """
    Joint generator combining multiple generators.
    Matches TEAM's behavior of shuffling at batch level rather than sample level.
    """

    def __init__(self, generators=(), shuffle=True, dataset_id=False, fake_id=None):
        assert len(generators), "JointGenerator requires at least one generator"
        self.generators = generators
        self.indexes = None
        self.shuffle = shuffle
        self.dataset_id = dataset_id
        self.fake_id = fake_id
        self.on_epoch_end()

    def __len__(self):
        return sum(len(generator) for generator in self.generators)

    def __getitem__(self, index):
        generator_id, batch_id = self.indexes[index]
        batch_inp, batch_out = self.generators[generator_id][batch_id]
        if self.dataset_id:
            if self.fake_id is None:
                dataset_id = torch.ones((batch_inp[0].shape[0], 1)) * generator_id
            else:
                dataset_id = torch.ones((batch_inp[0].shape[0], 1)) * self.fake_id
            batch_inp = list(batch_inp) + [dataset_id]
        return batch_inp, batch_out

    def on_epoch_end(self):
        """
        Reshuffle batch order WITHOUT recomposing batches.
        Does NOT call wrapped generators' on_epoch_end().
        """
        self.indexes = []
        for i, generator in enumerate(self.generators):
            self.indexes += [(i, j) for j in range(len(generator))]
        if self.shuffle:
            np.random.shuffle(self.indexes)


def wait_for_file(path, sleep_seconds=600, silent=False):
    while not os.path.exists(path):
        if not silent:
            print(
                f"File {path} for weight transfer missing. Sleeping for {sleep_seconds} seconds."
            )
        time.sleep(sleep_seconds)


def generator_from_config(
    config,
    data,
    event_metadata,
    time,
    batch_size=64,
    sampling_rate=100,
    pga=False,
    dataset_id=None,
):
    training_params = config["training_params"]

    if dataset_id is not None:
        generator_params = training_params.get(
            "generator_params", [training_params.copy()]
        )[dataset_id]
    else:
        generator_params = training_params.get(
            "generator_params", [training_params.copy()]
        )[0]

    noise_seconds = generator_params.get("noise_seconds", 5)
    cutout = int(sampling_rate * (noise_seconds + time))
    cutout = (cutout, cutout + 1)

    n_pga_targets = config["model_params"].get("n_pga_targets", 0)
    max_stations = config["model_params"]["max_stations"]
    generator_params["magnitude_resampling"] = 1
    generator_params["batch_size"] = batch_size
    generator_params["transform_target_only"] = generator_params.get(
        "transform_target_only", True
    )
    generator_params["upsample_high_station_events"] = None
    if generator_params.get("coord_keys", None) is not None:
        raise NotImplementedError(
            "Fixed coordinate keys are not implemented in location evaluation"
        )
    generator_params["translate"] = False
    generator = PreloadedEventGenerator(
        data=data,
        event_metadata=event_metadata,
        coords_target=True,
        cutout=cutout,
        pga_targets=n_pga_targets,
        max_stations=max_stations,
        sampling_rate=sampling_rate,
        select_first=True,
        shuffle=False,
        pga_mode=pga,
        **generator_params,
    )
    if dataset_id is not None and config["model_params"].get("dataset_bias", False):
        generator = JointGenerator(
            [generator], shuffle=False, dataset_id=True, fake_id=dataset_id
        )
    return generator


def gaussian_mixture_fully_vectorized(x, params, eps=1e-6):
    """
    Efficiently compute Gaussian mixture density values for given parameters.
    """
    if params.ndim == 2:
        alpha = np.reshape(params[:, 0], (1, -1))
        mu = np.reshape(params[:, 1], (1, -1))
        sigma = np.reshape(np.maximum(params[:, 2], eps), (1, -1))
        x = np.reshape(x, (-1, 1))
        density = (
            alpha
            * 1
            / (np.sqrt(2 * np.pi) * sigma)
            * np.exp(-((x - mu) ** 2) / (2 * sigma**2))
        )
        density = np.sum(density, axis=1)
    elif params.ndim == 3:
        alpha = np.expand_dims(params[:, :, 0], axis=0)
        mu = np.expand_dims(params[:, :, 1], axis=0)
        sigma = np.expand_dims(np.maximum(params[:, :, 2], eps), axis=0)
        x = np.reshape(x, (-1, 1, 1))
        density = (
            alpha
            * 1
            / (np.sqrt(2 * np.pi) * sigma)
            * np.exp(-((x - mu) ** 2) / (2 * sigma**2))
        )
        density = np.sum(density, axis=2).T
    else:
        raise ValueError("Params ndim must be 2 or 3")

    return density


def bin_search_quantile(pred, quantile, vmin=0, vmax=10):
    """
    Binary search to find quantile values from mixture density predictions.
    """
    min_val = vmin * np.ones((pred.shape[0], 1))
    max_val = vmax * np.ones((pred.shape[0], 1))

    for _ in range(14):
        mean_val = (min_val + max_val) / 2
        prob = np.sum(
            pred[:, :, 0] * (1 - norm.cdf((mean_val - pred[:, :, 1]) / pred[:, :, 2])),
            axis=-1,
            keepdims=True,
        )
        min_val = np.where(prob > quantile, mean_val, min_val)
        max_val = np.where(prob <= quantile, mean_val, max_val)

    pred = np.squeeze(min_val, axis=-1)
    return pred
