# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
# This file follows the structure of TEAM's loader.py.
#
import numpy as np
import pandas as pd
import h5py


def load_events(
    data_paths,
    limit=None,
    parts=None,
    shuffle_train_dev=False,
    custom_split=None,
    data_keys=None,
    overwrite_sampling_rate=None,
    min_mag=None,
    mag_key=None,
    decimate_events=None,
    station_blacklist=None,
    event_blacklist=None,
    force_train_events=None,
):
    """
    PyTorch equivalent of TEAM's load_events function
    Load earthquake events data from HDF5 files
    """
    if min_mag is not None and mag_key is None:
        raise ValueError("mag_key needs to be set to enforce magnitude threshold")
    if isinstance(data_paths, str):
        data_paths = [data_paths]
    if len(data_paths) > 1:
        raise NotImplementedError("Loading partitioned data is currently not supported")
    data_path = data_paths[0]

    blacklist_set = None
    if station_blacklist is not None:
        if isinstance(station_blacklist, str):
            with open(station_blacklist) as fh:
                codes = [ln.strip() for ln in fh if ln.strip() and not ln.strip().startswith("#")]
            blacklist_set = set(codes)
        else:
            blacklist_set = set(station_blacklist)
        if blacklist_set:
            print(f"Station blacklist: {len(blacklist_set)} stations — {sorted(blacklist_set)}")

    event_metadata = pd.read_hdf(data_path, "metadata/event_metadata")
    if min_mag is not None:
        event_metadata = event_metadata[event_metadata[mag_key] >= min_mag]
    for event_key in ["KiK_File", "#EventID", "EVENT", "event_id"]:
        if event_key in event_metadata.columns:
            break

    if event_blacklist is not None:
        if isinstance(event_blacklist, str):
            with open(event_blacklist) as fh:
                drop_ids = {
                    ln.strip()
                    for ln in fh
                    if ln.strip() and not ln.strip().startswith("#")
                }
        else:
            drop_ids = {str(x) for x in event_blacklist}
        if drop_ids:
            n_before = len(event_metadata)
            event_metadata = event_metadata[
                ~event_metadata[event_key].astype(str).isin(drop_ids)
            ]
            n_dropped = n_before - len(event_metadata)
            print(
                f"Event blacklist: {len(drop_ids)} id(s) requested, "
                f"{n_dropped} event(s) dropped — {sorted(drop_ids)}"
            )
            if n_dropped == 0:
                print("  WARNING: no events matched the blacklist")

    if limit:
        event_metadata = event_metadata.iloc[:limit]
    if parts:
        mask = TrainDevTestSplitter.run_method(
            event_metadata, custom_split, shuffle_train_dev, parts=parts
        )
        if force_train_events:
            mask = _force_into_train(
                event_metadata, event_key, mask, force_train_events,
                custom_split, shuffle_train_dev, parts, partial=bool(limit),
            )
        event_metadata = event_metadata[mask]

    if decimate_events is not None:
        event_metadata = event_metadata.iloc[::decimate_events]

    metadata = {}
    data = {}

    with h5py.File(data_path, "r") as f:
        for key in f["metadata"].keys():
            if key == "event_metadata":
                continue
            metadata[key] = f["metadata"][key].value if hasattr(f["metadata"][key], 'value') else f["metadata"][key][...]

        if overwrite_sampling_rate is not None:
            if metadata["sampling_rate"] % overwrite_sampling_rate != 0:
                raise ValueError(
                    f"Overwrite sampling ({overwrite_sampling_rate}) rate must be true divisor of sampling"
                    f' rate ({metadata["sampling_rate"]})'
                )
            decimate = metadata["sampling_rate"] // overwrite_sampling_rate
            metadata["sampling_rate"] = overwrite_sampling_rate
        else:
            decimate = 1

        skipped = 0
        skipped_blacklist = 0
        dropped_stations = 0
        contained = []
        for _, event in event_metadata.iterrows():
            event_name = str(event[event_key])
            if event_name not in f["data"]:
                skipped += 1
                contained += [False]
                continue
            g_event = f["data"][event_name]

            keep_mask = None
            if blacklist_set is not None and "stations" in g_event:
                stations_arr = g_event["stations"][...]
                station_codes = [s.decode() if isinstance(s, bytes) else s for s in stations_arr]
                keep_mask = np.array([c not in blacklist_set for c in station_codes], dtype=bool)
                if not keep_mask.all():
                    dropped_stations += int((~keep_mask).sum())
                if not keep_mask.any():
                    skipped_blacklist += 1
                    contained += [False]
                    continue

            contained += [True]
            for key in g_event:
                if data_keys is not None and key not in data_keys:
                    continue
                if key not in data:
                    data[key] = []
                if key == "waveforms":
                    arr = g_event[key][:, ::decimate, :]
                else:
                    arr = g_event[key].value if hasattr(g_event[key], 'value') else g_event[key][...]
                if keep_mask is not None and hasattr(arr, "shape") and arr.ndim >= 1 and arr.shape[0] == len(keep_mask):
                    arr = arr[keep_mask]
                data[key] += [arr]
                if key == "p_picks":
                    data[key][-1] //= decimate

        data_length = None
        for val in data.values():
            if data_length is None:
                data_length = len(val)
            assert len(val) == data_length

        if len(contained) < len(event_metadata):
            contained += [True for _ in range(len(event_metadata) - len(contained))]
        event_metadata = event_metadata[contained]
        if skipped > 0:
            print(f"Skipped {skipped} events")
        if blacklist_set is not None:
            print(f"Blacklist: dropped {dropped_stations} station-observations; "
                  f"skipped {skipped_blacklist} events with all-blacklisted stations")

    return event_metadata, data, metadata


def _force_into_train(event_metadata, event_key, mask, force_ids, split_name,
                      shuffle_train_dev, parts, partial=False):
    force_ids = {str(x) for x in force_ids}
    ids = event_metadata[event_key].astype(str)
    force = ids.isin(force_ids).to_numpy()
    missing = force_ids - set(ids[force])
    if missing and not partial:
        raise ValueError(f"force_train_events not in the metadata: {sorted(missing)}")
    test = TrainDevTestSplitter.run_method(
        event_metadata, split_name, shuffle_train_dev, parts=(False, False, True)
    )
    if (force & test).any():
        raise ValueError(f"force_train_events are in the test split: {sorted(force_ids)}")
    if parts[0] and not parts[1]:
        mask = mask | force
    elif parts[1] and not parts[0]:
        mask = mask & ~force
    print(f"Events forced into training: {sorted(force_ids - missing)}")
    return mask


class TrainDevTestSplitter:
    @staticmethod
    def run_method(event_metadata, name, shuffle_train_dev, parts):
        mask = np.zeros(len(event_metadata), dtype=bool)

        split_methods = {'test_2016': TrainDevTestSplitter.test_2016,
                         'test_2011': TrainDevTestSplitter.test_2011,
                         'test_2014': TrainDevTestSplitter.test_2014,
                         'test_2015': TrainDevTestSplitter.test_2015,
                         'no_test': TrainDevTestSplitter.no_test}

        if name is None or name == '':
            test_set = TrainDevTestSplitter.default(event_metadata)
        elif name in split_methods:
            test_set = split_methods[name](event_metadata)
        else:
            raise ValueError(f'Unknown split function: {name}')

        b1 = int(0.6 / 0.7 * np.sum(~test_set))
        train_set = np.zeros(np.sum(~test_set), dtype=bool)
        train_set[:b1] = True

        if shuffle_train_dev:
            np.random.seed(len(event_metadata))  # The same length of data always gets split the same way
            np.random.shuffle(train_set)

        if parts[0] and parts[1]:
            mask[~test_set] = True
        elif parts[0]:
            mask[~test_set] = train_set
        elif parts[1]:
            mask[~test_set] = ~train_set
        if parts[2]:
            mask[test_set] = True

        return mask

    @staticmethod
    def default(event_metadata):
        test_set = np.zeros(len(event_metadata), dtype=bool)
        b2 = int(0.7 * len(event_metadata))
        test_set[b2:] = True
        return test_set

    @staticmethod
    def test_2016(event_metadata):
        test_set = np.array([x[:4] == '2016' for x in event_metadata['Time']])
        return test_set

    @staticmethod
    def test_2011(event_metadata):
        test_set = np.array([x[:4] == '2011' for x in event_metadata['Origin_Time(JST)']])
        return test_set

    @staticmethod
    def test_2014(event_metadata):
        test_set = np.array([x[:4] == '2014' for x in event_metadata['origin_time']])
        return test_set

    @staticmethod
    def test_2015(event_metadata):
        test_set = np.array([x[:4] == '2015' for x in event_metadata['origin_time']])
        return test_set

    @staticmethod
    def no_test(event_metadata):
        return np.zeros(len(event_metadata), dtype=bool)