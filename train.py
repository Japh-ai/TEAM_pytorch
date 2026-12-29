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
# Usage:
#   python train.py --config configs/chile_pga.json --use_flexible_models
#   python train.py --config configs/chile_pga.json --use_flexible_models --test_run
#   python train.py --config configs/chile_pga.json --use_flexible_models --continue_ensemble
#
# TensorBoard (logs saved to <weight_path>/tensorboard/):
#   tensorboard --logdir <weight_path>/tensorboard

import numpy as np
import h5py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import pickle
import argparse
import json
import time
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter


def unwrap_model(model):
    """Get the underlying model from DataParallel wrapper (or return as-is if not wrapped)."""
    return model.module if isinstance(model, nn.DataParallel) else model


def log_random_checkpoint(filepath, stage_name):
    """Log random state checkpoint to losses.txt"""
    import hashlib

    state = np.random.get_state()
    hash_val = hashlib.md5(str(state[1][:10]).encode()).hexdigest()[:8]
    current_state = np.random.get_state()
    next_rand = np.random.random()
    np.random.set_state(current_state)

    msg = f"CHECKPOINT: {stage_name} | Hash={hash_val} Next={next_rand:.8f}\n"
    print(msg.strip())
    with open(filepath, "a") as f:
        f.write(msg)


def write_dataset_info(filepath, x_data, y_data, data_split="train"):
    """Write dataset statistics and sample information to a text file."""
    with open(filepath, "a") as f:
        f.write(f"\n{'='*60}\n")
        f.write(f"Dataset Information - {data_split.upper()}\n")
        f.write(f"{'='*60}\n")
        f.write(f"Total samples: {len(y_data)}\n")
        f.write(f"Data shape: {x_data.shape}\n")
        f.write(f"\nTarget Statistics (y):\n")
        f.write(f"  Mean: {np.mean(y_data):.6f}\n")
        f.write(f"  Std: {np.std(y_data):.6f}\n")
        f.write(f"  Min: {np.min(y_data):.6f}\n")
        f.write(f"  Max: {np.max(y_data):.6f}\n")
        f.write(f"  Median: {np.median(y_data):.6f}\n")
        f.write(f"  25th percentile: {np.percentile(y_data, 25):.6f}\n")
        f.write(f"  75th percentile: {np.percentile(y_data, 75):.6f}\n")

        f.write(f"\nInput Statistics (X):\n")
        f.write(f"  Mean: {np.mean(x_data):.6f}\n")
        f.write(f"  Std: {np.std(x_data):.6f}\n")
        f.write(f"  Min: {np.min(x_data):.6f}\n")
        f.write(f"  Max: {np.max(x_data):.6f}\n")

        f.write(f"\nFirst 5 target samples: {y_data[:5].tolist()}\n")
        f.write(f"Last 5 target samples: {y_data[-5:].tolist()}\n")
        f.write(f"\n")


def write_event_dataset_info(filepath, event_metadata, data_split="train", key="MA"):
    """Write event-level dataset statistics to a text file."""
    magnitudes = np.array(event_metadata[key])
    num_events = len(magnitudes)

    with open(filepath, "a") as f:
        f.write(f"\n{'='*60}\n")
        f.write(f"Event Dataset Information - {data_split.upper()} \n")
        f.write(f"{'='*60}\n")
        f.write(f"Total events: {num_events}\n")
        f.write(f"Magnitude key: {key}\n")
        f.write(f"\nMagnitude Statistics:\n")
        f.write(f"  Mean: {np.mean(magnitudes):.6f}\n")
        f.write(f"  Std: {np.std(magnitudes):.6f}\n")
        f.write(f"  Min: {np.min(magnitudes):.6f}\n")
        f.write(f"  Max: {np.max(magnitudes):.6f}\n")
        f.write(f"  Median: {np.median(magnitudes):.6f}\n")
        f.write(f"  25th percentile: {np.percentile(magnitudes, 25):.6f}\n")
        f.write(f"  75th percentile: {np.percentile(magnitudes, 75):.6f}\n")

        f.write(f"\nFirst 5 magnitudes: {magnitudes[:5].tolist()}\n")
        f.write(f"Last 5 magnitudes: {magnitudes[-5:].tolist()}\n")
        f.write(f"\n")


class TrainingMonitor:
    """Training monitoring with auto-updating saved plots (no GUI windows)"""

    def __init__(
        self,
        title="Training Progress",
        save_path="training_progress.png",
        lr_patience=None,
        n_gpus=1,
    ):
        self.train_losses = []
        self.val_losses = []
        self.epochs = []
        self.learning_rates = []
        self.best_val_loss = float("inf")
        self.best_val_epoch = 0
        self.title = title
        self.save_path = save_path
        self.lr_patience = lr_patience
        self.n_gpus = n_gpus

        plt.ioff()

    def update(
        self, epoch, train_loss, val_loss, learning_rate=None, elapsed_time=None
    ):
        """Update plots with new training metrics and save to file"""
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        if learning_rate is not None:
            self.learning_rates.append(learning_rate)

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.best_val_epoch = epoch

        subtitle_parts = []
        if self.lr_patience is not None:
            subtitle_parts.append(f"LR patience={self.lr_patience}")
        gpu_label = f"{self.n_gpus} GPUs" if self.n_gpus > 1 else "1 GPU"
        subtitle_parts.append(gpu_label)
        if elapsed_time is not None:
            h, rem = divmod(int(elapsed_time), 3600)
            m, s = divmod(rem, 60)
            subtitle_parts.append(f"Elapsed: {h}h {m:02d}m {s:02d}s")
        subtitle = " | ".join(subtitle_parts)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle(f"{self.title} - Epoch {epoch}\n{subtitle}", fontsize=11)

        ax1.plot(self.epochs, self.train_losses, "b-", label="Train Loss", linewidth=2)
        ax1.plot(self.epochs, self.val_losses, "r-", label="Val Loss", linewidth=2)

        ax1.axhline(
            y=self.best_val_loss, color="r", linestyle="--", alpha=0.5, linewidth=1
        )
        ax1.plot(
            self.best_val_epoch,
            self.best_val_loss,
            "r*",
            markersize=15,
            label=f"Best Val={self.best_val_loss:.4f} (ep {self.best_val_epoch})",
        )

        ax1.legend()
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training & Validation Loss")
        ax1.grid(True)

        if len(self.train_losses) > 0:
            ax1.text(
                0.02,
                0.98,
                f"Latest: Train={train_loss:.4f}, Val={val_loss:.4f}\nBest Val={self.best_val_loss:.4f} (epoch {self.best_val_epoch})",
                transform=ax1.transAxes,
                verticalalignment="top",
                fontsize=9,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
            )

        if self.learning_rates:
            ax2.semilogy(
                self.epochs,
                self.learning_rates,
                "g-",
                label="Learning Rate",
                linewidth=2,
            )
            ax2.legend()
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("Learning Rate (log scale)")
            lr_title = "Learning Rate Schedule"
            if self.lr_patience is not None:
                lr_title += f" (patience={self.lr_patience})"
            ax2.set_title(lr_title)
            ax2.grid(True)

            ax2.text(
                0.02,
                0.98,
                f"Current LR: {learning_rate:.2e}",
                transform=ax2.transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="lightgreen", alpha=0.8),
            )
        else:
            ax2.text(
                0.5,
                0.5,
                "Learning Rate\nwill appear\nwhen available",
                transform=ax2.transAxes,
                ha="center",
                va="center",
                bbox=dict(boxstyle="round", facecolor="lightgray", alpha=0.8),
            )

        plt.tight_layout()

        fig.savefig(self.save_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)  # Close to free memory

    def save_final_plot(self, filename):
        """Save final plot with different name"""
        if os.path.exists(self.save_path):
            import shutil

            shutil.copy2(self.save_path, filename)
            print(f"Final plot saved to {filename}")


sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), "src", "utils"))
sys.path.append(os.path.join(os.path.dirname(__file__), "src", "data_loading"))

from src.utils import util
from src.data_loading import loader
from src import models


def seed_everything(seed=42):
    """Set seeds for reproducibility - PyTorch equivalent of TEAM's seed_np_tf"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _split_decay_params(module, weight_decay):
    """Split a module's parameters into decay (2D+ weights) and no-decay (biases,
    LayerNorm/BatchNorm scale+bias, embeddings) groups — standard AdamW practice.
    """
    decay, no_decay = [], []
    for name, p in module.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay,    "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _seed_worker(worker_id):
    """Each DataLoader worker gets a distinct NumPy / Python / torch seed so
    parallel workers don't produce identical random augmentations."""
    import random
    seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def _identity_collate(batch):
    """Pass-through collate: keep whatever the dataset returned (a full batch).
    Avoids default_collate, which would convert numpy arrays to tensors and
    preserve their float64 dtype — the in-loop FloatTensor cast assumes
    arrays remain numpy until then."""
    return batch


def make_batch_loader(dataset, num_workers):
    """Wrap a batch-generator Dataset (where __getitem__(i) returns a whole
    batch) in a torch DataLoader so batches are prepared by worker processes
    in the background.
    """
    n = max(int(num_workers), 0)
    kwargs = dict(
        batch_size=None,
        num_workers=n,
        collate_fn=_identity_collate,
        pin_memory=False,
        worker_init_fn=_seed_worker,
        persistent_workers=False,
    )
    if n > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **kwargs)


def build_optimizer(module, training_params):
    """Build the optimizer from training_params.
    """
    name = str(training_params.get("optimizer", "adam")).lower()
    lr = training_params["lr"]
    eps = training_params.get("optimizer_eps", 1e-7)
    weight_decay = training_params.get("weight_decay", 0.0)
    if name == "adam":
        if weight_decay != 0.0:
            raise ValueError(
                "weight_decay > 0 with optimizer='adam' uses PyTorch's L2-coupled "
                "Adam, which is NOT the same as AdamW. Use optimizer='adamw' instead."
            )
        return optim.Adam(module.parameters(), lr=lr, eps=eps)
    if name == "adamw":
        groups = _split_decay_params(module, weight_decay)
        return optim.AdamW(groups, lr=lr, eps=eps)
    raise ValueError(f"Unknown optimizer '{name}'. Supported: adam, adamw")


def clip_grad_norm_per_parameter(parameters, max_norm):
    """
    Clip gradients per-parameter to match Keras clipnorm behavior.
    """
    for param in parameters:
        if param.grad is not None:
            param_norm = param.grad.data.norm(2)
            if param_norm > max_norm:
                clip_coef = max_norm / (param_norm + 1e-6)
                param.grad.data.mul_(clip_coef)


def transfer_weights(
    model,
    weights_path,
    ensemble_load=False,
    wait_for_load=False,
    ens_id=None,
    sleeptime=600,
):
    """
    PyTorch equivalent of TEAM's transfer_weights function.
    Loads weights from a .pth checkpoint into model.

    Handles borehole channel mismatch (TEAM-equivalent):
    - Joint model trained with borehole=True has conv1d in_channels=64
    - Fine-tune model with borehole=False has conv1d in_channels=32
    - When mismatch detected: take first 32 channels of checkpoint weight, scale ×2
    """
    if ensemble_load:
        weights_path = os.path.join(weights_path, str(ens_id))

    if wait_for_load:
        while True:
            if os.path.isdir(weights_path):
                candidates = [f for f in os.listdir(weights_path)
                              if f.startswith("event-") and f.endswith(".pth")]
                if candidates:
                    break
            print(f"Waiting for checkpoint in {weights_path}... sleeping {sleeptime}s")
            time.sleep(sleeptime)

    if os.path.isdir(weights_path):
        candidates = sorted(
            [f for f in os.listdir(weights_path)
             if f.startswith("event-") and f.endswith(".pth")]
        )
        if not candidates:
            raise FileNotFoundError(f"No event-*.pth found in {weights_path}")
        weights_path = os.path.join(weights_path, candidates[-1])

    print(f"Loading weights from: {weights_path}")
    state_dict = torch.load(weights_path, map_location="cpu")
    model_state = unwrap_model(model).state_dict()

    conv1d_key = "waveform_model.conv1d_pipeline.layers.0.weight"
    if conv1d_key in state_dict and conv1d_key in model_state:
        model_in_ch = model_state[conv1d_key].shape[1]
        ckpt_in_ch = state_dict[conv1d_key].shape[1]
        if model_in_ch != ckpt_in_ch:
            if model_in_ch == 32 and ckpt_in_ch == 64:
                print(f"Borehole mismatch: checkpoint has {ckpt_in_ch} in_channels, "
                      f"model expects {model_in_ch}. Taking first 32 channels × 2.")
                state_dict[conv1d_key] = state_dict[conv1d_key][:, :32, :] * 2
            elif model_in_ch == 64 and ckpt_in_ch == 32:
                print(f"Borehole mismatch: checkpoint has {ckpt_in_ch} in_channels, "
                      f"model expects {model_in_ch}. Duplicating channels ÷2.")
                w = state_dict[conv1d_key]
                state_dict[conv1d_key] = torch.cat([w, w], dim=1) / 2

    matched = {
        k: v for k, v in state_dict.items()
        if k in model_state and v.shape == model_state[k].shape
    }
    skipped = [k for k in state_dict if k not in matched]

    unwrap_model(model).load_state_dict(matched, strict=False)
    print(f"Transferred {len(matched)} of {len(state_dict)} weights."
          f"{f' Skipped: {skipped}' if skipped else ''}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--test_run", action="store_true")  # Test run with less data
    parser.add_argument(
        "--no_multiprocessing", action="store_true"
    )  # Prevents certain deadlocks
    parser.add_argument(
        "--continue_ensemble", action="store_true"
    )  # Continues a stopped ensemble training
    parser.add_argument(
        "--use_flexible_models", action="store_true"
    )  # Use flexible configurable models instead of hardcoded models.py
    parser.add_argument(
        "--seed", type=int, default=None
    )  # Override seed for multi-seed experiments
    args = parser.parse_args()

    config = json.load(open(args.config, "r"))
    seed = args.seed if args.seed is not None else config.get("seed", 42)
    seed_everything(seed)
    config["seed"] = seed  # Store so it's available downstream

    use_flexible_models = args.use_flexible_models or config.get(
        "use_flexible_models", False
    )

    if use_flexible_models:
        print("Using flexible configuration-driven models")
        try:
            from src import models_flexible
        except ImportError as e:
            print(f"ERROR: Cannot import flexible models: {e}")
            print(
                "Please ensure model_components.py and models_flexible.py are in src/"
            )
            sys.exit(1)
    else:
        print("Using standard models.py ")

    training_params = config["training_params"]
    generator_params = training_params.get("generator_params", [training_params.copy()])
    if not os.path.isdir(training_params["weight_path"]):
        os.makedirs(training_params["weight_path"], exist_ok=True)
    listdir = os.listdir(training_params["weight_path"])
    if not args.continue_ensemble and listdir:
        if len(listdir) != 1 or listdir[0] != "config.json":
            raise ValueError(
                f'Weight path needs to be empty. ({training_params["weight_path"]})'
            )

    tb_writer = SummaryWriter(log_dir=os.path.join(training_params["weight_path"], "tensorboard"))

    with open(os.path.join(training_params["weight_path"], "config.json"), "w") as f:
        json.dump(config, f, indent=4)

    print("Loading data")
    if args.test_run:
        limit = 5000
    else:
        limit = None

    if not isinstance(training_params["data_path"], list):
        training_params["data_path"] = [training_params["data_path"]]

    assert len(generator_params) == len(training_params["data_path"])

    overwrite_sampling_rate = training_params.get("overwrite_sampling_rate", None)

    full_data_train = [
        loader.load_events(
            data_path,
            limit=limit,
            parts=(True, False, False),
            shuffle_train_dev=generator.get("shuffle_train_dev", False),
            custom_split=generator.get("custom_split", None),
            min_mag=generator.get("min_mag", None),
            mag_key=generator.get("key", "MA"),
            overwrite_sampling_rate=overwrite_sampling_rate,
            decimate_events=generator.get("decimate_events", None),
            station_blacklist=generator.get("station_blacklist", None),
            event_blacklist=generator.get("event_blacklist", None),
            force_train_events=generator.get("force_train_events", None),
        )
        for data_path, generator in zip(training_params["data_path"], generator_params)
    ]

    full_data_dev = [
        loader.load_events(
            data_path,
            limit=limit,
            parts=(False, True, False),
            shuffle_train_dev=generator.get("shuffle_train_dev", False),
            custom_split=generator.get("custom_split", None),
            min_mag=generator.get("min_mag", None),
            mag_key=generator.get("key", "MA"),
            overwrite_sampling_rate=overwrite_sampling_rate,
            decimate_events=generator.get("decimate_events", None),
            station_blacklist=generator.get("station_blacklist", None),
            event_blacklist=generator.get("event_blacklist", None),
            force_train_events=generator.get("force_train_events", None),
        )
        for data_path, generator in zip(training_params["data_path"], generator_params)
    ]

    event_metadata_train = [d[0] for d in full_data_train]
    data_train = [d[1] for d in full_data_train]
    metadata_train = [d[2] for d in full_data_train]
    event_metadata_dev = [d[0] for d in full_data_dev]
    data_dev = [d[1] for d in full_data_dev]
    metadata_dev = [d[2] for d in full_data_dev]
    sampling_rate = metadata_train[0]["sampling_rate"]
    assert all(
        m["sampling_rate"] == sampling_rate for m in metadata_train + metadata_dev
    )
    waveforms = data_train[0]["waveforms"]

    max_stations = config["model_params"]["max_stations"]
    config["model_params"]["n_datasets"] = len(data_train)

    ensemble = config.get("ensemble", 1)

    initial_log_path = os.path.join(training_params["weight_path"], "losses.txt")
    with open(initial_log_path, "w") as f:  # 'w' to create fresh file
        f.write(f"\n{'='*60}\n")
        f.write(f"INITIAL DATA LOADED (before any transformations)\n")
        f.write(f"{'='*60}\n")
        f.write(f"Test run limit: {limit}\n")

        for i, (event_meta_train, event_meta_dev) in enumerate(
            zip(event_metadata_train, event_metadata_dev)
        ):
            key = generator_params[i].get("key", "MA")
            dataset_label = f" - Dataset {i}" if len(event_metadata_train) > 1 else ""
            f.write(f"\n{dataset_label}\n")
            f.write(f"  Train events: {len(event_meta_train[key])}\n")
            f.write(f"  Dev events: {len(event_meta_dev[key])}\n")
            train_mags = np.array(event_meta_train[key])
            dev_mags = np.array(event_meta_dev[key])

            f.write(
                f"  Train magnitudes - mean: {np.mean(train_mags):.4f}, "
                f"std: {np.std(train_mags):.4f}, "
                f"min: {np.min(train_mags):.4f}, "
                f"max: {np.max(train_mags):.4f}\n"
            )
            f.write(
                f"  Dev magnitudes - mean: {np.mean(dev_mags):.4f}, "
                f"std: {np.std(dev_mags):.4f}, "
                f"min: {np.min(dev_mags):.4f}, "
                f"max: {np.max(dev_mags):.4f}\n"
            )
            f.write(f"  First 5 train mags: {train_mags[:5].tolist()}\n")
            f.write(f"  Last 5 train mags: {train_mags[-5:].tolist()}\n")

    super_config = config.copy()
    super_training_params = training_params.copy()
    super_model_params = config["model_params"].copy()
    for ens_id in range(ensemble):
        if ensemble > 1:
            print(f"Starting ensemble member {ens_id + 1}/{ensemble}")
            seed_everything(ens_id)

            config = super_config.copy()
            config["ens_id"] = ens_id
            training_params = super_training_params.copy()
            training_params["weight_path"] = os.path.join(
                training_params["weight_path"], f"{ens_id}"
            )
            config["training_params"] = training_params
            config["model_params"] = super_model_params.copy()

            if training_params.get("ensemble_rotation", False):
                config["model_params"]["rotation"] = np.pi / 4 * ens_id / (ensemble - 1)

            if args.continue_ensemble and os.path.isdir(training_params["weight_path"]):
                hist_path = os.path.join(training_params["weight_path"], "hist.pkl")
                if os.path.isfile(hist_path):
                    continue
                else:
                    raise ValueError(
                        f"Can not continue unclean ensemble. Checking for {hist_path} failed."
                    )

            if not os.path.isdir(training_params["weight_path"]):
                os.makedirs(training_params["weight_path"], exist_ok=True)

            with open(
                os.path.join(training_params["weight_path"], "config.json"), "w"
            ) as f:
                json.dump(config, f, indent=4)

        if config["model_params"].get("dataset_bias", False):
            n_data_paths = len(training_params.get("data_path", [""]))
            config["model_params"].setdefault("n_datasets", n_data_paths)
            print(f"dataset_bias enabled: n_datasets={config['model_params']['n_datasets']}")

        print("Building model")
        if use_flexible_models:
            single_station_model, full_model = (
                models_flexible.build_flexible_transformer_model(
                    config=config["model_params"],
                    trace_length=data_train[0]["waveforms"][0].shape[1],
                )
            )
        else:
            single_station_model, full_model = models.build_transformer_model(
                **config["model_params"],
                trace_length=data_train[0]["waveforms"][0].shape[1],
            )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")

        single_station_model = single_station_model.to(device)
        full_model = full_model.to(device)

        with torch.no_grad():
            trace_length = data_train[0]["waveforms"][0].shape[1]
            max_stations = config["model_params"]["max_stations"]
            n_pga = config["model_params"].get("n_pga_targets", 0)
            borehole = config["model_params"].get("borehole", False)
            n_channels = 6 if borehole else 3
            n_meta = 4 if borehole else 3
            dummy_waveforms = torch.zeros(
                1, max_stations, trace_length, n_channels, device=device
            )
            dummy_metadata = torch.zeros(1, max_stations, n_meta, device=device)
            dummy_inputs = [dummy_waveforms, dummy_metadata]
            if n_pga > 0:
                dummy_pga = torch.zeros(1, n_pga, 3, device=device)
                dummy_inputs.append(dummy_pga)
            full_model(dummy_inputs)

        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
            single_station_model = nn.DataParallel(single_station_model)
            full_model = nn.DataParallel(full_model)

        print("Step 1: Training setup complete!")

        ss_params = sum(p.numel() for p in single_station_model.parameters())
        fm_params = sum(p.numel() for p in full_model.parameters())
        print(f"Single station model parameters: {ss_params}")
        print(f"Full model parameters: {fm_params}")

        # === DIAGNOSTICS: Log model info to losses.txt ===
        losses_filepath = os.path.join(training_params["weight_path"], "losses.txt")
        with open(losses_filepath, "a") as f:
            f.write(f"\n{'='*60}\n")
            f.write("DIAGNOSTIC REPORT\n")
            f.write(f"{'='*60}\n")
            f.write(f"Device: {device}\n")
            f.write(f"Single station model parameters: {ss_params}\n")
            f.write(f"Full model parameters: {fm_params}\n")
            f.write(
                f"Weight sharing (same object): {unwrap_model(single_station_model).waveform_model is unwrap_model(full_model).waveform_model}\n"
            )
            f.write(f"\nModel layer summary:\n")
            for name, param in unwrap_model(single_station_model).named_parameters():
                f.write(f"  {name}: shape={list(param.shape)}, numel={param.numel()}\n")

        print(
            f"  waveform conv2d[0] weight sample: {unwrap_model(single_station_model).waveform_model.conv2d_pipeline.layers[0].weight.data[0,0,0,:].tolist()}"
        )
        initial_waveform_weights = (
            unwrap_model(single_station_model)
            .waveform_model.conv2d_pipeline.layers[0]
            .weight.data.clone()
        )

        np.random.seed(config.get("seed", 42))

        if "single_station_model_path" in training_params:
            print("Loading single station model")
            unwrap_model(single_station_model).load_state_dict(
                torch.load(training_params["single_station_model_path"])
            )
        elif "transfer_model_path" not in training_params:
            print("Starting single station training")

            optimizer = build_optimizer(single_station_model, training_params)

            key = generator_params[0]["key"]
            filter_single_station_by_pick = training_params.get(
                "filter_single_station_by_pick", False
            )
            x_train = np.concatenate(
                data_train[0]["waveforms"], axis=0
            )  # Flatten all station waveforms
            x_dev = np.concatenate(data_dev[0]["waveforms"], axis=0)
            y_train = np.concatenate(
                [
                    np.full(
                        x.shape[0], mag
                    )  # All stations from same event get same magnitude label
                    for x, mag in zip(
                        data_train[0]["waveforms"], event_metadata_train[0][key]
                    )
                ]
            )
            y_dev = np.concatenate(
                [
                    np.full(x.shape[0], mag)
                    for x, mag in zip(
                        data_dev[0]["waveforms"], event_metadata_dev[0][key]
                    )
                ]
            )
            with open(losses_filepath, "a") as f:
                f.write(f"\n{'='*60}\n")
                f.write(
                    f"SINGLE STATION DATA - After concatenation, before filtering\n"
                )
                f.write(f"{'='*60}\n")
                f.write(f"Train samples: {len(y_train)}\n")
                f.write(f"Dev samples: {len(y_dev)}\n")
                f.write(f"Train shape: {x_train.shape}\n")
                f.write(f"Dev shape: {x_dev.shape}\n")

            train_mask = (x_train != 0).any(axis=(1, 2))
            dev_mask = (x_dev != 0).any(axis=(1, 2))
            if filter_single_station_by_pick:
                picks_train = np.concatenate(data_train[0]["p_picks"], axis=0)
                train_mask = np.logical_and(train_mask, picks_train < 3000)
                picks_dev = np.concatenate(data_dev[0]["p_picks"], axis=0)
                dev_mask = np.logical_and(dev_mask, picks_dev < 3000)

            with open(losses_filepath, "a") as f:
                f.write(f"\nFiltering applied:\n")
                f.write(
                    f"  filter_single_station_by_pick: {filter_single_station_by_pick}\n"
                )
                f.write(
                    f"  Train samples kept: {np.sum(train_mask)} / {len(train_mask)} "
                    f"({100*np.sum(train_mask)/len(train_mask):.2f}%)\n"
                )
                f.write(
                    f"  Dev samples kept: {np.sum(dev_mask)} / {len(dev_mask)} "
                    f"({100*np.sum(dev_mask)/len(dev_mask):.2f}%)\n"
                )

            x_train = x_train[train_mask]
            y_train = y_train[train_mask]
            x_dev = x_dev[dev_mask]
            y_dev = y_dev[dev_mask]

            write_dataset_info(losses_filepath, x_train, y_train, "train")
            write_dataset_info(losses_filepath, x_dev, y_dev, "dev")

            print(
                f"Single station training data: {x_train.shape[0]} train, {x_dev.shape[0]} dev samples"
            )

            x_train = torch.FloatTensor(x_train).to(device)
            y_train = torch.FloatTensor(y_train).to(device)
            x_dev = torch.FloatTensor(x_dev).to(device)
            y_dev = torch.FloatTensor(y_dev).to(device)

            print("Step 2: Single station data prepared!")
            print(f"Training tensor shapes: X={x_train.shape}, y={y_train.shape}")
            noise_seconds = generator_params[0].get("noise_seconds", 5)
            cutout = (
                sampling_rate * (noise_seconds + generator_params[0]["cutout_start"]),
                sampling_rate * (noise_seconds + generator_params[0]["cutout_end"]),
            )
            sliding_window = generator_params[0].get("sliding_window", False)

            print(f"Cutout parameters: {cutout}, sliding_window: {sliding_window}")
            train_generator = util.DataGenerator(
                x_train.cpu().numpy(),
                np.expand_dims(np.expand_dims(y_train.cpu().numpy(), axis=1), axis=2),
                batch_size=generator_params[0]["batch_size"],
                cutout=cutout,
                label_smoothing=True,
                sliding_window=sliding_window,
            )

            validation_generator = util.DataGenerator(
                x_dev.cpu().numpy(),
                np.expand_dims(np.expand_dims(y_dev.cpu().numpy(), axis=1), axis=2),
                batch_size=generator_params[0]["batch_size"],
                cutout=cutout,
                oversample=3,
                sliding_window=sliding_window,
            )

            print(
                f"DataGenerators created: batch_size={generator_params[0]['batch_size']}"
            )
            print(
                f"Train batches: {len(train_generator)}, Dev batches: {len(validation_generator)}"
            )

            # === DIAGNOSTICS: Log data & generator info ===
            with open(losses_filepath, "a") as f:
                f.write(f"\n{'='*60}\n")
                f.write(f"DATA & GENERATOR DIAGNOSTICS\n")
                f.write(f"{'='*60}\n")
                f.write(f"Cutout range: {cutout}\n")
                f.write(f"Sliding window: {sliding_window}\n")
                f.write(f"Batch size: {generator_params[0]['batch_size']}\n")
                f.write(f"Train batches per epoch: {len(train_generator)}\n")
                f.write(f"Val batches per epoch: {len(validation_generator)}\n")
                f.write(f"Train oversample: 1 (default)\n")
                f.write(f"Val oversample: 3\n")
                f.write(f"Label smoothing (train): True\n")
                f.write(f"Label smoothing (val): False\n")
                sample_x = train_generator.X[0]
                f.write(f"\nFirst training sample stats:\n")
                f.write(f"  shape: {sample_x.shape}\n")
                f.write(f"  dtype: {sample_x.dtype}\n")
                f.write(f"  min: {sample_x.min():.6f}, max: {sample_x.max():.6f}\n")
                f.write(f"  mean: {sample_x.mean():.6f}, std: {sample_x.std():.6f}\n")
                f.write(
                    f"  non-zero count: {np.count_nonzero(sample_x)}/{sample_x.size}\n"
                )
                f.write(
                    f"First 5 y_train values: {train_generator.y[:5, 0, 0].tolist()}\n"
                )
                f.write(
                    f"First 5 y_dev values: {validation_generator.y[:5, 0, 0].tolist()}\n"
                )

            from models import mixture_density_loss, mixture_density_crps, dirichlet_prior
            import torch.nn.utils as utils
            _ss_loss_name = training_params.get("loss_function", "log_likelihood")
            if _ss_loss_name == "crps":
                mixture_density_loss = mixture_density_crps
                print("Single-station loss: CRPS")
            else:
                print("Single-station loss: log-likelihood")
            dirichlet_gamma = training_params.get("dirichlet_gamma", 0)
            if dirichlet_gamma != 0:
                print(f"Single-station Dirichlet prior: gamma={dirichlet_gamma}")

            epochs_single_station = training_params["epochs_single_station"]
            clipnorm = training_params["clipnorm"]

            single_station_start_time = time.time()
            print(f"Starting single station training: {epochs_single_station} epochs")

            print(f"Starting single station training: {epochs_single_station} epochs")

            best_val_loss = float("inf")

            lr_patience = training_params.get("lr_decay_patience_single", 4)

            n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
            monitor = TrainingMonitor(
                "Single Station Training",
                os.path.join(
                    training_params["weight_path"], "single_station_progress.png"
                ),
                lr_patience=lr_patience,
                n_gpus=max(n_gpus, 1),
            )
            warmup_epochs = training_params.get("warmup_epochs", 0)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=0.3,
                patience=lr_patience,
                verbose=True,
                threshold=0,  # Match Keras min_delta=0 default
            )
            if warmup_epochs > 0:
                base_lr = training_params["lr"]
                warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer, lambda epoch: (epoch + 1) / warmup_epochs
                )

            with open(losses_filepath, "a") as f:
                f.write(f"\n{'='*60}\n")
                f.write(f"Training Single Station Model\n")
                opt_name = training_params.get("optimizer", "adam")
                wd = training_params.get("weight_decay", 0.0)
                opt_eps = training_params.get("optimizer_eps", 1e-7)
                f.write(f"Optimizer: {opt_name}(lr={training_params['lr']}, eps={opt_eps}, weight_decay={wd})\n")
                f.write(f"Clipnorm: {clipnorm}\n")
                f.write(
                    f"LR scheduler: ReduceLROnPlateau(patience={lr_patience}, factor=0.3, threshold=0)\n"
                )
                if warmup_epochs > 0:
                    f.write(f"LR warmup: {warmup_epochs} epochs\n")
                f.write(f"Epochs: {epochs_single_station}\n")
                f.write(f"{'='*60}\n")

            log_random_checkpoint(
                losses_filepath, "Before Single-Station Training Loop"
            )

            # ================================================================
            print("\n" + "=" * 60)
            print("FIRST BATCH DIAGNOSTICS (before training)")
            print("=" * 60)

            single_station_model.eval()
            with torch.no_grad():
                first_batch_x, first_batch_y = train_generator[0]
                first_cutout = train_generator.last_cutout
                first_batch_x = torch.FloatTensor(first_batch_x).to(device)
                first_batch_y = torch.FloatTensor(first_batch_y).to(device)

                initial_outputs = single_station_model(first_batch_x)
                initial_train_loss = mixture_density_loss(
                    first_batch_y, initial_outputs
                )

                first_val_x, first_val_y = validation_generator[0]
                val_cutout = validation_generator.last_cutout
                first_val_x = torch.FloatTensor(first_val_x).to(device)
                first_val_y = torch.FloatTensor(first_val_y).to(device)

                initial_val_outputs = single_station_model(first_val_x)
                initial_val_loss = mixture_density_loss(
                    first_val_y, initial_val_outputs
                )

            with open(losses_filepath, "a") as f:
                f.write(f"\n{'='*60}\n")
                f.write(f"FIRST BATCH DIAGNOSTICS (before any training)\n")
                f.write(f"{'='*60}\n")
                f.write(f"Train batch cutout: {first_cutout}\n")
                f.write(f"Val batch cutout: {val_cutout}\n")
                f.write(f"\nTrain batch input (X):\n")
                f.write(f"  shape: {first_batch_x.shape}\n")
                f.write(
                    f"  min: {first_batch_x.min().item():.6f}, max: {first_batch_x.max().item():.6f}\n"
                )
                f.write(
                    f"  mean: {first_batch_x.mean().item():.6f}, std: {first_batch_x.std().item():.6f}\n"
                )
                f.write(
                    f"  zeros fraction: {(first_batch_x == 0).float().mean().item():.4f}\n"
                )
                f.write(f"\nTrain batch target (y):\n")
                f.write(f"  shape: {first_batch_y.shape}\n")
                f.write(f"  first 10 values: {first_batch_y[:10, 0, 0].tolist()}\n")
                f.write(
                    f"  min: {first_batch_y.min().item():.4f}, max: {first_batch_y.max().item():.4f}\n"
                )
                f.write(f"\nModel output:\n")
                f.write(f"  shape: {initial_outputs.shape}\n")
                f.write(
                    f"  alpha (first sample): {initial_outputs[0, :, 0].tolist()}\n"
                )
                f.write(f"  mu (first sample): {initial_outputs[0, :, 1].tolist()}\n")
                f.write(
                    f"  sigma (first sample): {initial_outputs[0, :, 2].tolist()}\n"
                )
                f.write(f"\nInitial losses:\n")
                f.write(f"  Train batch loss: {initial_train_loss.item():.6f}\n")
                f.write(f"  Val batch loss: {initial_val_loss.item():.6f}\n")

            print(f"First train batch loss: {initial_train_loss.item():.6f}")
            print(f"First val batch loss: {initial_val_loss.item():.6f}")
            print("=" * 60 + "\n")

            lr_reduction_count = 0
            prev_lr = training_params["lr"]
            epoch_pbar = tqdm(
                range(epochs_single_station), desc="Single Station Training", leave=True
            )
            for epoch in epoch_pbar:

                single_station_model.train()
                train_loss = 0.0
                train_reg = 0.0
                train_batches = 0

                # === DIAGNOSTICS: Per-batch loss header for epoch 1 ===
                if epoch == 0:
                    with open(losses_filepath, "a") as f:
                        f.write(f"\n--- Epoch 1 per-batch train losses ---\n")

                train_batch_pbar = tqdm(
                    range(len(train_generator)),
                    desc=f"Epoch {epoch+1}/{epochs_single_station}",
                    leave=False,
                )

                for i in train_batch_pbar:

                    batch_x, batch_y = train_generator[i]
                    batch_x = torch.FloatTensor(batch_x).to(device)
                    batch_y = torch.FloatTensor(batch_y).to(device)

                    optimizer.zero_grad()

                    outputs = single_station_model(batch_x)

                    loss_pure = mixture_density_loss(batch_y, outputs)
                    reg = dirichlet_prior(outputs[:, :, 0], gamma=dirichlet_gamma) if dirichlet_gamma != 0 else 0.0
                    loss = loss_pure + reg

                    loss.backward()

                    # === DIAGNOSTICS: Log gradient norms for first 3 batches of epoch 1 ===
                    if epoch == 0 and i < 3:
                        with open(losses_filepath, "a") as f:
                            f.write(
                                f"\n--- Epoch 1, Batch {i} gradient diagnostics ---\n"
                            )
                            f.write(f"  Loss: {loss.item():.6f}\n")
                            f.write(f"  Cutout: {train_generator.last_cutout}\n")
                            total_norm = 0.0
                            clipped_params = 0
                            for name, param in unwrap_model(
                                single_station_model
                            ).named_parameters():
                                if param.grad is not None:
                                    pnorm = param.grad.data.norm(2).item()
                                    total_norm += pnorm**2
                                    if pnorm > clipnorm:
                                        clipped_params += 1
                                    if i == 0:  # Only first batch to keep it short
                                        f.write(
                                            f"  grad_norm {name}: {pnorm:.6f}{' [CLIPPED]' if pnorm > clipnorm else ''}\n"
                                        )
                            total_norm = total_norm**0.5
                            f.write(
                                f"  Total gradient norm (before clip): {total_norm:.6f}\n"
                            )
                            f.write(f"  Params clipped: {clipped_params}\n")

                    # === DIAGNOSTICS: Log per-batch losses for epoch 1 ===
                    if epoch == 0:
                        with open(losses_filepath, "a") as f:
                            f.write(
                                f"  batch {i}: loss={loss.item():.6f} cutout={train_generator.last_cutout}\n"
                            )

                    clip_grad_norm_per_parameter(
                        single_station_model.parameters(), clipnorm
                    )

                    optimizer.step()

                    train_loss += loss.item()
                    train_reg += reg.item() if dirichlet_gamma != 0 else 0.0
                    train_batches += 1

                avg_train_loss = train_loss / train_batches
                avg_train_reg = train_reg / train_batches

                single_station_model.eval()
                val_loss = 0.0
                val_reg = 0.0
                val_batches = 0

                # === DIAGNOSTICS: Per-batch val loss header for epoch 1 ===
                if epoch == 0:
                    with open(losses_filepath, "a") as f:
                        f.write(f"\n--- Epoch 1 per-batch val losses ---\n")

                with torch.no_grad():
                    for i in range(len(validation_generator)):
                        batch_x, batch_y = validation_generator[i]
                        batch_x = torch.FloatTensor(batch_x).to(device)
                        batch_y = torch.FloatTensor(batch_y).to(device)

                        outputs = single_station_model(batch_x)
                        loss_pure = mixture_density_loss(batch_y, outputs)
                        reg = dirichlet_prior(outputs[:, :, 0], gamma=dirichlet_gamma) if dirichlet_gamma != 0 else 0.0
                        loss = loss_pure + reg
                        val_loss += loss.item()
                        val_reg += reg.item() if dirichlet_gamma != 0 else 0.0
                        val_batches += 1

                        # === DIAGNOSTICS: Per-batch val losses for epoch 1 ===
                        if epoch == 0:
                            with open(losses_filepath, "a") as f:
                                f.write(
                                    f"  batch {i}: loss={loss.item():.6f} cutout={validation_generator.last_cutout}\n"
                                )

                avg_val_loss = val_loss / val_batches
                avg_val_reg = val_reg / val_batches
                current_lr = optimizer.param_groups[0]["lr"]

                monitor.update(
                    epoch + 1,
                    avg_train_loss,
                    avg_val_loss,
                    current_lr,
                    elapsed_time=time.time() - single_station_start_time,
                )

                tb_writer.add_scalars('single_station/loss', {'train': avg_train_loss, 'val': avg_val_loss}, epoch + 1)
                tb_writer.add_scalar('single_station/lr', current_lr, epoch + 1)
                tb_writer.add_scalar('single_station/best_val_loss', best_val_loss, epoch + 1)
                if dirichlet_gamma != 0:
                    tb_writer.add_scalar('single_station/reg', avg_train_reg, epoch + 1)
                for name, param in unwrap_model(single_station_model).named_parameters():
                    tb_writer.add_histogram(f'single_station/weights/{name}', param, epoch + 1)
                    if param.grad is not None:
                        tb_writer.add_histogram(f'single_station/grads/{name}', param.grad, epoch + 1)

                epoch_pbar.set_postfix(
                    {
                        "train_loss": f"{avg_train_loss:.4f}",
                        "val_loss": f"{avg_val_loss:.4f}",
                        "lr": f"{current_lr:.2e}",
                    }
                )

                print(
                    f"Epoch {epoch+1}/{epochs_single_station}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}"
                )

                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    filepath = os.path.join(
                        training_params["weight_path"],
                        f"single-station-{epoch+1:02d}.pth",
                    )
                    torch.save(
                        unwrap_model(single_station_model).state_dict(), filepath
                    )
                    print(f"Saved best model: {filepath}")

                if warmup_epochs > 0 and epoch < warmup_epochs:
                    warmup_scheduler.step()
                else:
                    scheduler.step(avg_val_loss)

                new_lr = optimizer.param_groups[0]["lr"]
                lr_was_reduced = new_lr < prev_lr
                if lr_was_reduced:
                    lr_reduction_count += 1
                prev_lr = new_lr

                with open(losses_filepath, "a") as f:
                    f.write(f"\nSingle Station Model - Epoch {epoch + 1}:\n")
                    f.write(f"  val_loss: {avg_val_loss:.6f}\n")
                    f.write(f"  loss: {avg_train_loss:.6f}\n")
                    if dirichlet_gamma != 0:
                        f.write(f"  val_loss_pure: {avg_val_loss - avg_val_reg:.6f}\n")
                        f.write(f"  loss_pure: {avg_train_loss - avg_train_reg:.6f}\n")
                        f.write(f"  val_reg: {avg_val_reg:.6f}\n")
                        f.write(f"  reg: {avg_train_reg:.6f}\n")
                    f.write(f"  lr: {current_lr:.8f}\n")
                    if lr_was_reduced:
                        f.write(
                            f"  >>> LR REDUCED to {new_lr:.8f} (reduction #{lr_reduction_count})\n"
                        )
                    if avg_val_loss < best_val_loss:
                        f.write(f"  >>> NEW BEST val_loss\n")

                    # === DIAGNOSTICS B: Weight norms per epoch ===
                    key_layers = {
                        "waveform_model.conv2d_pipeline.layers.0.weight": "conv2d_0",
                        "waveform_model.conv1d_pipeline.layers.0.weight": "conv1d_0",
                        "waveform_model.mlp.network.0.weight": "wf_mlp_0",
                        "mlp_mag_single_station.network.0.weight": "mag_mlp_0",
                        "output_model_single_station.mu_layer.weight": "mu",
                    }
                    f.write(f"  weight_norms:")
                    for name, param in unwrap_model(
                        single_station_model
                    ).named_parameters():
                        if name in key_layers:
                            f.write(
                                f" {key_layers[name]}={param.data.norm(2).item():.4f}"
                            )
                    f.write(f"\n")


                train_generator.on_epoch_end()
                validation_generator.on_epoch_end()

            single_station_elapsed = time.time() - single_station_start_time
            h, rem = divmod(int(single_station_elapsed), 3600)
            m, s = divmod(rem, 60)
            print(
                f"Step 3: Single station training complete! (Total time: {h}h {m:02d}m {s:02d}s)"
            )

            print(
                f"  single_station waveform conv2d[0] weight sample: {unwrap_model(single_station_model).waveform_model.conv2d_pipeline.layers[0].weight.data[0,0,0,:].tolist()}"
            )
            print(
                f"  full_model waveform conv2d[0] weight sample: {unwrap_model(full_model).waveform_model.conv2d_pipeline.layers[0].weight.data[0,0,0,:].tolist()}"
            )
            weights_changed = not torch.allclose(
                initial_waveform_weights,
                unwrap_model(single_station_model)
                .waveform_model.conv2d_pipeline.layers[0]
                .weight.data,
            )
            print(f"  Weights changed during training: {weights_changed}")

            monitor.save_final_plot(
                os.path.join(
                    training_params["weight_path"],
                    f"single_station_final_{int(time.time())}.png",
                )
            )

            del x_train
            del x_dev

        else:
            print("Transfer model path specified - skipping single station training")

        print("Step 3: Single station phase complete!")

        print(f"\n{'='*60}")
        print("FULL MODEL CONFIGURATION")
        print(f"{'='*60}")

        model_params = config["model_params"]
        print(f"Architecture:")
        print(f"  Model type: transformer")
        print(f"  Max stations: {model_params.get('max_stations', 25)}")
        print(f"  Transformer layers: {model_params.get('transformer_layers', 6)}")
        print(
            f"  Multi-head attention heads: {model_params.get('mad_params', {}).get('n_heads', 10)}"
        )
        print(
            f"  FFN hidden dim: {model_params.get('ffn_params', {}).get('hidden_dim', 1000)}"
        )
        print(f"  Hidden dropout: {model_params.get('hidden_dropout', 0.0)}")
        print(
            f"  Attention dropout: {model_params.get('mad_params', {}).get('att_dropout', 0.0)}"
        )

        print(f"Embeddings & Features:")
        print(
            f"  Waveform model dims: {model_params.get('waveform_model_dims', [500, 500, 500])}"
        )
        print(
            f"  Position embedding wavelengths: {model_params.get('wavelength', [[0.01, 10], [0.01, 10], [0.01, 10]])}"
        )
        print(f"  Borehole mode: {model_params.get('borehole', False)}")
        print(
            f"  Event token init range: {model_params.get('event_token_init_range', None)}"
        )
        print(f"  No event token: {model_params.get('no_event_token', False)}")

        print(f"Output Configuration:")
        print(
            f"  Output MLP dims: {model_params.get('output_mlp_dims', [150, 100, 50, 30, 10])}"
        )
        print(
            f"  Output location dims: {model_params.get('output_location_dims', [150, 100, 50, 50, 50])}"
        )
        print(
            f"  Magnitude mixture components: {model_params.get('magnitude_mixture', 5)}"
        )
        print(
            f"  Location mixture components: {model_params.get('location_mixture', 5)}"
        )
        print(f"  PGA mixture components: {model_params.get('pga_mixture', 5)}")
        print(f"  PGA targets: {model_params.get('n_pga_targets', 0)}")

        print(f"Bias Settings:")
        print(
            f"  Magnitude bias (mu/sigma): {model_params.get('bias_mag_mu', 1.8)}/{model_params.get('bias_mag_sigma', 0.2)}"
        )
        print(
            f"  Location bias (mu/sigma): {model_params.get('bias_loc_mu', 0)}/{model_params.get('bias_loc_sigma', 1)}"
        )

        training_params_info = config["training_params"]
        print(f"Training Configuration:")
        print(f"  Learning rate: {training_params_info.get('lr', 0.001)}")
        print(f"  Gradient clipping norm: {training_params_info.get('clipnorm', 1.0)}")
        print(
            f"  Single station epochs: {training_params_info.get('epochs_single_station', 25)}"
        )
        print(
            f"  Full model epochs: {training_params_info.get('epochs_full_model', 100)}"
        )
        print(
            f"  LR decay patience single station model: {training_params_info.get('lr_decay_patience_single', 6)}"
        )
        print(f"  Workers: {training_params_info.get('workers', 10)}")
        print(
            f"  Ensemble rotation: {training_params_info.get('ensemble_rotation', False)}"
        )

        if model_params.get("rotation_anchor"):
            print(f"  Rotation anchor: {model_params['rotation_anchor']}")

        if "load_model_path" in training_params:
            print("Loading full model")
            unwrap_model(full_model).load_state_dict(
                torch.load(training_params["load_model_path"])
            )

        if "transfer_model_path" in training_params:
            print("Transfering model weights")
            ensemble_load = training_params.get("ensemble_load", False)
            wait_for_load = training_params.get("wait_for_load", False)
            transfer_weights(
                full_model,
                training_params["transfer_model_path"],
                ensemble_load=ensemble_load,
                wait_for_load=wait_for_load,
                ens_id=ens_id,
            )

        print(
            f"  full_model waveform conv2d[0] weight sample: {unwrap_model(full_model).waveform_model.conv2d_pipeline.layers[0].weight.data[0,0,0,:].tolist()}"
        )

        _fm_loss_name = training_params.get("loss_function", "log_likelihood")
        _scalar_loss = models.mixture_density_crps if _fm_loss_name == "crps" else models.mixture_density_loss
        print(f"Full-model scalar loss: {_fm_loss_name}")
        dirichlet_gamma = training_params.get("dirichlet_gamma", 0)
        if dirichlet_gamma != 0:
            print(f"Full-model Dirichlet prior: gamma={dirichlet_gamma}")
        gamma_sigma = training_params.get("gamma_sigma", 0)
        if gamma_sigma != 0:
            print(f"Full-model sigma regularization: gamma_sigma={gamma_sigma}")

        def location_loss(y_true, y_pred):
            return models.mixture_density_loss(y_true, y_pred, eps=1e-5, d=3)

        no_event_token = config["model_params"].get("no_event_token", False)
        use_pga_mask = training_params.get("use_pga_mask", True)
        if not use_pga_mask:
            print("PGA masking disabled - (averaging over all positions including padding)")
        optimizer = build_optimizer(full_model, training_params)

        if not no_event_token:
            losses = {
                "magnitude": _scalar_loss,
                "location": location_loss,
            }
        else:
            losses = {}

        n_pga_targets = config["model_params"].get("n_pga_targets", 0)

        if n_pga_targets:

            def pga_loss(y_true, y_pred, mask=None):
                """
                PGA loss with proper masking support.
                CRITICAL: In TEAM, Keras's Masking(0) layer automatically creates sample weights
                that exclude padded positions. This must be done explicitly in PyTorch.
                """
                return models.time_distributed_loss(
                    y_true,
                    y_pred,
                    _scalar_loss,
                    mean=True,
                    kwloss={"mean": False},
                    mask=mask,
                    debug=(
                        (epoch == 0 and i == 0)
                        if "epoch" in locals() and "i" in locals()
                        else False
                    ),
                )

            losses["pga"] = pga_loss

        print(f"Configured losses: {list(losses.keys())}")
        loss_weights = training_params["loss_weights"]

        full_model_config = {
            "losses": losses,
            "loss_weights": loss_weights,
            "optimizer": optimizer,
        }
        print(
            f"Full model compiled with losses: {list(losses.keys())}, loss_weights: {loss_weights}"
        )

        train_generators = []
        validation_generators = []

        print(f"\n{'='*60}")
        print("DATA GENERATOR CONFIGURATION")
        print(f"{'='*60}")

        for i, generator_param_set in enumerate(generator_params):
            print(f"\nDataset {i+1} Generator Configuration:")
            print(f"  Data path: {training_params['data_path'][i]}")
            print(f"  Train events: {len(event_metadata_train[i])}")
            print(f"  Validation events: {len(event_metadata_dev[i])}")

            noise_seconds = generator_param_set.get("noise_seconds", 5)
            cutout_start = generator_param_set["cutout_start"]
            cutout_end = generator_param_set["cutout_end"]
            cutout = (
                sampling_rate * (noise_seconds + cutout_start),
                sampling_rate * (noise_seconds + cutout_end),
            )

            generator_param_set["transform_target_only"] = generator_param_set.get(
                "transform_target_only", True
            )

            # EXPLICIT PARAMETER LOGGING - All critical parameters visible
            print(f"  Core Parameters:")
            print(f"    batch_size: {generator_param_set.get('batch_size', 32)}")
            print(f"    key (magnitude): {generator_param_set.get('key', 'MA')}")
            print(f"    custom_split: {generator_param_set.get('custom_split', None)}")
            print(
                f"    shuffle_train_dev: {generator_param_set.get('shuffle_train_dev', False)}"
            )

            print(f"  Waveform Processing:")
            print(f"    cutout_start: {cutout_start} s")
            print(f"    cutout_end: {cutout_end} s")
            print(f"    noise_seconds: {noise_seconds} s")
            print(f"    cutout (samples): {cutout}")
            print(
                f"    trigger_based: {generator_param_set.get('trigger_based', False)}"
            )

            print(f"  Data Augmentation & Resampling:")
            print(
                f"    min_upsample_magnitude: {generator_param_set.get('min_upsample_magnitude', 2)}"
            )
            print(
                f"    magnitude_resampling: {generator_param_set.get('magnitude_resampling', 3)}"
            )
            print(
                f"    upsample_high_station_events: {generator_param_set.get('upsample_high_station_events', 1)}"
            )
            print(
                f"    selection_skew: {generator_param_set.get('selection_skew', None)}"
            )
            print(
                f"    pga_selection_skew: {generator_param_set.get('pga_selection_skew', None)}"
            )

            print(f"  Data Quality & Safety:")
            print(
                f"    disable_station_foreshadowing: {generator_param_set.get('disable_station_foreshadowing', False)}"
            )
            print(
                f"    pga_from_inactive: {generator_param_set.get('pga_from_inactive', False)}"
            )
            print(
                f"    transform_target_only: {generator_param_set.get('transform_target_only', True)}"
            )

            print(f"  Coordinate Processing:")
            print(
                f"    scale_metadata: {generator_param_set.get('scale_metadata', True)}"
            )
            print(
                f"    pos_offset: {generator_param_set.get('pos_offset', (-21, -69))}"
            )
            print(f"    translate: {generator_param_set.get('translate', False)}")

            # Validate critical parameters exist
            required_params = ["batch_size", "cutout_start", "cutout_end", "key"]
            missing_params = [
                p for p in required_params if p not in generator_param_set
            ]
            if missing_params:
                raise ValueError(
                    f"Missing required generator parameters: {missing_params}"
                )

            if generator_param_set.get("disable_station_foreshadowing", False) == False:
                print(
                    f"  WARNING: disable_station_foreshadowing=False may cause data leakage!"
                )

            if (
                generator_param_set.get("pga_from_inactive", False) == False
                and n_pga_targets > 0
            ):
                print(
                    f"  WARNING: pga_from_inactive=False with PGA targets - may limit PGA data!"
                )

            print("  Dataset ready")

            train_generators += [
                util.PreloadedEventGenerator(  # shuffle is True by default
                    data=data_train[i],
                    event_metadata=event_metadata_train[i],
                    coords_target=True,
                    label_smoothing=True,
                    station_blinding=True,
                    cutout=cutout,
                    pga_targets=n_pga_targets,
                    max_stations=max_stations,
                    sampling_rate=sampling_rate,
                    no_event_token=no_event_token,
                    **generator_param_set,
                )
            ]

            old_oversample = generator_param_set.get("oversample", 1)
            generator_param_set["oversample"] = 4
            validation_generators += [
                util.PreloadedEventGenerator(
                    data=data_dev[i],
                    event_metadata=event_metadata_dev[i],
                    coords_target=True,
                    station_blinding=True,
                    label_smoothing=False,
                    cutout=cutout,
                    pga_targets=n_pga_targets,
                    max_stations=max_stations,
                    sampling_rate=sampling_rate,
                    no_event_token=no_event_token,
                    **generator_param_set,
                )
            ]
            generator_param_set["oversample"] = old_oversample


        if len(train_generators) == 1:
            dataset_bias = config["model_params"].get("dataset_bias", False)
            train_generator = util.JointGenerator(
                train_generators, shuffle=True, dataset_id=dataset_bias
            )
            validation_generator = util.JointGenerator(
                validation_generators, shuffle=True, dataset_id=dataset_bias
            )
        else:
            dataset_bias = config["model_params"].get("dataset_bias", False)
            train_generator = util.JointGenerator(
                train_generators, shuffle=True, dataset_id=dataset_bias
            )
            validation_generator = util.JointGenerator(
                validation_generators, shuffle=True, dataset_id=dataset_bias
            )

        print(
            f"Full model generators created: train batches={len(train_generator)}, dev batches={len(validation_generator)}"
        )

        # Log generator dataset expansion - CRITICAL for debugging
        for i, gen in enumerate(train_generator.generators):
            gen.write_dataset_expansion_log(losses_filepath, f"train_dataset_{i}")
        for i, gen in enumerate(validation_generator.generators):
            gen.write_dataset_expansion_log(losses_filepath, f"validation_dataset_{i}")

        with open(losses_filepath, "a") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"Generator Configuration Parameters\n")
            f.write(f"{'='*60}\n")
            gp = generator_params[0]
            f.write(f"  batch_size: {gp.get('batch_size', 32)}\n")
            f.write(f"  magnitude_resampling: {gp.get('magnitude_resampling', 3)}\n")
            f.write(
                f"  min_upsample_magnitude: {gp.get('min_upsample_magnitude', 2)}\n"
            )
            f.write(
                f"  upsample_high_station_events: {gp.get('upsample_high_station_events', None)}\n"
            )
            f.write(f"  oversample (train): {gp.get('oversample', 1)}\n")
            f.write(f"  oversample (validation): 4\n")
            f.write(f"  selection_skew: {gp.get('selection_skew', None)}\n")
            f.write(f"  pga_selection_skew: {gp.get('pga_selection_skew', None)}\n")
            f.write(f"  select_first: {gp.get('select_first', False)}\n")
            f.write(f"  trigger_based: {gp.get('trigger_based', False)}\n")
            f.write(f"  station_blinding: True\n")
            f.write(f"  label_smoothing (train): True\n")
            f.write(f"  sliding_window: {gp.get('sliding_window', False)}\n")
            f.write(f"  cutout_start: {gp.get('cutout_start')} s\n")
            f.write(f"  cutout_end: {gp.get('cutout_end')} s\n")
            f.write(f"  translate: {gp.get('translate', False)}\n")
            f.write(
                f"  transform_target_only: {gp.get('transform_target_only', True)}\n"
            )
            f.write(f"  pos_offset: {gp.get('pos_offset', (-21, -69))}\n")

        print("Logging first batch statistics...")
        first_batch = train_generator[0]
        inputs, outputs = first_batch
        waveforms, metadata = inputs[0], inputs[1]

        with open(losses_filepath, "a") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"First Batch Statistics (Train Generator)\n")
            f.write(f"{'='*60}\n")
            f.write(f"  Batch size: {waveforms.shape[0]}\n")
            f.write(f"  Waveforms shape: {waveforms.shape}\n")
            f.write(f"  Metadata shape: {metadata.shape}\n")

            station_counts = (waveforms != 0).any(axis=(2, 3)).sum(axis=1)
            f.write(
                f"  Stations per event - min: {station_counts.min()}, max: {station_counts.max()}, mean: {station_counts.mean():.2f}\n"
            )

            f.write(f"  Waveform statistics:\n")
            f.write(f"    Mean: {waveforms.mean():.6f}\n")
            f.write(f"    Std: {waveforms.std():.6f}\n")
            f.write(f"    Min: {waveforms.min():.6f}\n")
            f.write(f"    Max: {waveforms.max():.6f}\n")

            nonzero_metadata = metadata[metadata != 0]
            if len(nonzero_metadata) > 0:
                f.write(f"  Metadata (coordinates) statistics:\n")
                f.write(f"    Mean: {nonzero_metadata.mean():.6f}\n")
                f.write(f"    Std: {nonzero_metadata.std():.6f}\n")
                f.write(f"    Min: {nonzero_metadata.min():.6f}\n")
                f.write(f"    Max: {nonzero_metadata.max():.6f}\n")

            if len(outputs) > 0:
                magnitudes = outputs[0]
                f.write(f"  Magnitude distribution in batch:\n")
                f.write(f"    Mean: {magnitudes.mean():.6f}\n")
                f.write(f"    Std: {magnitudes.std():.6f}\n")
                f.write(f"    Min: {magnitudes.min():.6f}\n")
                f.write(f"    Max: {magnitudes.max():.6f}\n")
                f.write(f"    First 5: {magnitudes[:5].flatten().tolist()}\n")

        print(f"\n{'='*60}")
        print("TRAINING DATA SUMMARY")
        print(f"{'='*60}")

        total_train_events = sum(
            len(event_metadata_train[i]) for i in range(len(event_metadata_train))
        )
        total_val_events = sum(
            len(event_metadata_dev[i]) for i in range(len(event_metadata_dev))
        )

        print(f"Data Split Configuration:")
        print(f"  Custom split: {generator_params[0].get('custom_split', 'default')}")
        print(
            f"  Shuffle train/dev: {generator_params[0].get('shuffle_train_dev', False)}"
        )
        print(f"  Total training events: {total_train_events}")
        print(f"  Total validation events: {total_val_events}")
        print(
            f"  Train/Val ratio: {total_train_events/(total_train_events + total_val_events):.2f}/{total_val_events/(total_train_events + total_val_events):.2f}"
        )

        print(f"Training Batches:")
        print(f"  Train batches per epoch: {len(train_generator)}")
        print(f"  Validation batches per epoch: {len(validation_generator)}")
        print(f"  Batch size: {generator_params[0]['batch_size']}")
        print(
            f"  Training samples per epoch: ~{len(train_generator) * generator_params[0]['batch_size']}"
        )
        print(
            f"  Validation samples per epoch: ~{len(validation_generator) * generator_params[0]['batch_size']}"
        )

        augmentation_summary = []
        if generator_params[0].get("trigger_based", False):
            augmentation_summary.append("trigger-based masking")
        if generator_params[0].get("magnitude_resampling", 1) > 1:
            augmentation_summary.append(
                f"magnitude resampling ({generator_params[0]['magnitude_resampling']}x)"
            )
        if generator_params[0].get("selection_skew", None):
            augmentation_summary.append("exponential station selection")
        if generator_params[0].get("upsample_high_station_events", None) is not None:
            augmentation_summary.append(
                f"high-station event upsampling (/{generator_params[0]['upsample_high_station_events']})"
            )

        print(f"Active Augmentations:")
        if augmentation_summary:
            for aug in augmentation_summary:
                print(f"  - {aug}")
        else:
            print(f"  None (basic cutout only)")

        print("Step 4: Full model training setup complete!")

        for i, (event_meta_train, event_meta_dev) in enumerate(
            zip(event_metadata_train, event_metadata_dev)
        ):
            key = generator_params[i].get("key", "MA")
            dataset_label = f"Dataset {i}" if len(event_metadata_train) > 1 else ""
            write_event_dataset_info(
                losses_filepath, event_meta_train, f"train {dataset_label}", key
            )
            write_event_dataset_info(
                losses_filepath, event_meta_dev, f"dev {dataset_label}", key
            )

        filepath = os.path.join(training_params["weight_path"], "event-{epoch:02d}.pth")
        # PyTorch has no ModelCheckpoint; checkpointing is done in the training loop


        workers = training_params.get("workers", 10)
        use_multiprocessing = workers > 1

        if args.test_run or args.no_multiprocessing:
            use_multiprocessing = False
            workers = 1

        print(
            f"Training configuration: epochs={training_params['epochs_full_model']}, workers={workers}, multiprocessing={use_multiprocessing}"
        )

        epochs_full_model = training_params["epochs_full_model"]
        clipnorm = training_params["clipnorm"]

        print(f"Starting full model training: {epochs_full_model} epochs")
        full_model_start_time = time.time()

        best_val_loss = float("inf")

        lr_decay_patience_full = training_params.get("lr_decay_patience_full", 4)
        lr_patience = lr_decay_patience_full

        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        full_model_monitor = TrainingMonitor(
            "Full Model PGA Training",
            os.path.join(training_params["weight_path"], "full_model_progress.png"),
            lr_patience=lr_patience,
            n_gpus=max(n_gpus, 1),
        )
        warmup_epochs_full = training_params.get("warmup_epochs_full", 0)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.3,
            patience=lr_patience,
            verbose=True,
            threshold=0,  # Match Keras min_delta=0 default
        )
        if warmup_epochs_full > 0:
            warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda epoch: min(1.0, (epoch + 1) / warmup_epochs_full)
            )

        history = {"loss": [], "val_loss": []}

        loader_workers = 0 if (args.test_run or args.no_multiprocessing) else max(int(workers) - 1, 0)
        train_loader = make_batch_loader(train_generator, num_workers=loader_workers)
        val_loader = make_batch_loader(validation_generator, num_workers=loader_workers)
        print(f"DataLoader workers: {loader_workers} (config workers={workers})")

        with open(losses_filepath, "a") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"Training Full Model\n")
            f.write(f"{'='*60}\n")

        log_random_checkpoint(losses_filepath, "Before Full-Model Training Loop")

        full_epoch_pbar = tqdm(
            range(epochs_full_model), desc="Full Model Training", leave=True
        )
        for epoch in full_epoch_pbar:
            if epoch < 2:
                log_random_checkpoint(
                    losses_filepath, f"Full-Model Epoch {epoch+1} Begin"
                )

            if epoch == 0:
                with open(losses_filepath, "a") as f:
                    f.write(f"\n{'='*60}\n")
                    f.write(f"Index Order Verification (First Epoch)\n")
                    f.write(f"{'='*60}\n")
                    f.write(f"  First 20 indexes from train_generator.indexes:\n")
                    first_20 = train_generator.indexes[:20]
                    f.write(f"    {first_20}\n")
                    f.write(
                        f"  Total indexes in generator: {len(train_generator.indexes)}\n"
                    )
                    f.write(f"  Shuffle enabled: {train_generator.shuffle}\n")

            full_model.train()
            train_loss = 0.0
            train_reg = 0.0
            train_sigma_reg = 0.0
            train_batches = 0

            train_batch_pbar = tqdm(
                train_loader,
                total=len(train_generator),
                desc=f"Full Model Epoch {epoch+1}/{epochs_full_model}",
                leave=False,
            )
            for i, (inputs, outputs) in enumerate(train_batch_pbar):
                if epoch < 2 and i < 3:
                    log_random_checkpoint(
                        losses_filepath,
                        f"Full-Model Epoch {epoch+1} Batch {i} Before __getitem__",
                    )

                if isinstance(inputs, (list, tuple)):
                    inputs = [
                        (
                            torch.FloatTensor(x).to(device)
                            if isinstance(x, np.ndarray)
                            else x.to(device)
                        )
                        for x in inputs
                    ]
                if isinstance(outputs, (list, tuple)):
                    outputs = [
                        (
                            torch.FloatTensor(x).to(device)
                            if isinstance(x, np.ndarray)
                            else x.to(device)
                        )
                        for x in outputs
                    ]

                optimizer.zero_grad()

                predictions = full_model(inputs)

                total_loss = 0.0
                for loss_name, loss_func in full_model_config["losses"].items():
                    loss_weight = full_model_config["loss_weights"].get(loss_name, 1.0)
                    if loss_name == "magnitude":
                        loss_value = loss_func(outputs[0], predictions[0])
                    elif loss_name == "location":
                        loss_value = loss_func(outputs[1], predictions[1])
                    elif loss_name == "pga":
                        idx = 0 if no_event_token else 2
                        pga_mask = (
                            (inputs[2] != 0).any(dim=2) if (len(inputs) > 2 and use_pga_mask) else None
                        )
                        loss_value = loss_func(outputs[idx], predictions[idx], pga_mask)
                    else:
                        loss_value = loss_func(outputs, predictions)
                    total_loss += loss_weight * loss_value

                batch_reg = 0.0
                batch_sigma_reg = 0.0
                if (dirichlet_gamma != 0 or gamma_sigma != 0) and n_pga_targets > 0:
                    pga_idx = 0 if no_event_token else 2
                    pga_pred = predictions[pga_idx]  # (B, S, M, 3) for d=1: [alpha, mu, sigma]
                    B, S, M = pga_pred.shape[:3]
                    if dirichlet_gamma != 0:
                        pga_alpha = pga_pred[:, :, :, 0]  # (B, S, M)
                        batch_reg = models.dirichlet_prior(
                            pga_alpha.reshape(B * S, M), gamma=dirichlet_gamma
                        )
                        total_loss = total_loss + batch_reg
                    if gamma_sigma != 0:
                        pga_sigma = pga_pred[:, :, :, 2]  # (B, S, M)
                        batch_sigma_reg = models.sigma_regularization(
                            pga_sigma.reshape(B * S, M), gamma_sigma=gamma_sigma
                        )
                        total_loss = total_loss + batch_sigma_reg

                total_loss.backward()

                clip_grad_norm_per_parameter(full_model.parameters(), clipnorm)

                optimizer.step()

                train_loss += total_loss.item()
                train_reg += batch_reg.item() if dirichlet_gamma != 0 and n_pga_targets > 0 else 0.0
                train_sigma_reg += batch_sigma_reg.item() if gamma_sigma != 0 and n_pga_targets > 0 else 0.0
                train_batches += 1

                if epoch < 2 and i < 3:
                    log_random_checkpoint(
                        losses_filepath,
                        f"Full-Model Epoch {epoch+1} Batch {i} After optimizer.step",
                    )

            avg_train_loss = train_loss / train_batches
            avg_train_reg = train_reg / train_batches
            avg_train_sigma_reg = train_sigma_reg / train_batches if train_batches > 0 else 0.0

            if epoch < 2:
                log_random_checkpoint(
                    losses_filepath, f"Full-Model Epoch {epoch+1} Before Validation"
                )

            full_model.eval()
            val_loss = 0.0
            val_reg = 0.0
            val_sigma_reg = 0.0
            val_batches = 0

            with torch.no_grad():
                for i, (inputs, outputs) in enumerate(val_loader):
                    if isinstance(inputs, (list, tuple)):
                        inputs = [
                            (
                                torch.FloatTensor(x).to(device)
                                if isinstance(x, np.ndarray)
                                else x.to(device)
                            )
                            for x in inputs
                        ]
                    if isinstance(outputs, (list, tuple)):
                        outputs = [
                            (
                                torch.FloatTensor(x).to(device)
                                if isinstance(x, np.ndarray)
                                else x.to(device)
                            )
                            for x in outputs
                        ]

                    predictions = full_model(inputs)

                    total_loss = 0.0
                    for loss_name, loss_func in full_model_config["losses"].items():
                        loss_weight = full_model_config["loss_weights"].get(
                            loss_name, 1.0
                        )
                        if loss_name == "magnitude":
                            loss_value = loss_func(outputs[0], predictions[0])
                        elif loss_name == "location":
                            loss_value = loss_func(outputs[1], predictions[1])
                        elif loss_name == "pga":
                            idx = 0 if no_event_token else 2
                            pga_mask = (
                                (inputs[2] != 0).any(dim=2) if (len(inputs) > 2 and use_pga_mask) else None
                            )
                            loss_value = loss_func(
                                outputs[idx], predictions[idx], pga_mask
                            )
                        else:
                            loss_value = loss_func(outputs, predictions)
                        total_loss += loss_weight * loss_value

                    batch_reg = 0.0
                    batch_sigma_reg = 0.0
                    if (dirichlet_gamma != 0 or gamma_sigma != 0) and n_pga_targets > 0:
                        pga_idx = 0 if no_event_token else 2
                        pga_pred = predictions[pga_idx]  # (B, S, M, 3)
                        B, S, M = pga_pred.shape[:3]
                        if dirichlet_gamma != 0:
                            pga_alpha = pga_pred[:, :, :, 0]
                            batch_reg = models.dirichlet_prior(
                                pga_alpha.reshape(B * S, M), gamma=dirichlet_gamma
                            )
                            total_loss = total_loss + batch_reg
                        if gamma_sigma != 0:
                            pga_sigma = pga_pred[:, :, :, 2]
                            batch_sigma_reg = models.sigma_regularization(
                                pga_sigma.reshape(B * S, M), gamma_sigma=gamma_sigma
                            )
                            total_loss = total_loss + batch_sigma_reg

                    val_loss += total_loss.item()
                    val_reg += batch_reg.item() if dirichlet_gamma != 0 and n_pga_targets > 0 else 0.0
                    val_sigma_reg += batch_sigma_reg.item() if gamma_sigma != 0 and n_pga_targets > 0 else 0.0
                    val_batches += 1

            avg_val_loss = val_loss / val_batches
            avg_val_reg = val_reg / val_batches
            avg_val_sigma_reg = val_sigma_reg / val_batches if val_batches > 0 else 0.0
            current_lr = optimizer.param_groups[0]["lr"]

            if epoch < 2:
                log_random_checkpoint(
                    losses_filepath, f"Full-Model Epoch {epoch+1} After Validation"
                )

            full_model_monitor.update(
                epoch + 1,
                avg_train_loss,
                avg_val_loss,
                current_lr,
                elapsed_time=time.time() - full_model_start_time,
            )

            tb_writer.add_scalars('full_model/loss', {'train': avg_train_loss, 'val': avg_val_loss}, epoch + 1)
            tb_writer.add_scalar('full_model/lr', current_lr, epoch + 1)
            tb_writer.add_scalar('full_model/best_val_loss', best_val_loss, epoch + 1)
            if dirichlet_gamma != 0:
                tb_writer.add_scalar('full_model/reg', avg_train_reg, epoch + 1)
            if gamma_sigma != 0:
                tb_writer.add_scalar('full_model/sigma_reg', avg_train_sigma_reg, epoch + 1)
            for name, param in unwrap_model(full_model).named_parameters():
                tb_writer.add_histogram(f'full_model/weights/{name}', param, epoch + 1)
                if param.grad is not None:
                    tb_writer.add_histogram(f'full_model/grads/{name}', param.grad, epoch + 1)

            full_epoch_pbar.set_postfix(
                {
                    "train_loss": f"{avg_train_loss:.4f}",
                    "val_loss": f"{avg_val_loss:.4f}",
                    "lr": f"{current_lr:.2e}",
                }
            )

            history["loss"].append(avg_train_loss)
            history["val_loss"].append(avg_val_loss)

            print(
                f"Epoch {epoch+1}/{epochs_full_model}: train_loss={avg_train_loss:.4f}, val_loss={avg_val_loss:.4f}"
            )

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                save_filepath = filepath.format(epoch=epoch + 1)
                torch.save(unwrap_model(full_model).state_dict(), save_filepath)
                print(f"Saved best model: {save_filepath}")

            if warmup_epochs_full > 0 and epoch < warmup_epochs_full:
                warmup_scheduler.step()
            else:
                scheduler.step(avg_val_loss)

            with open(losses_filepath, "a") as f:
                f.write(f"\nFull Model - Epoch {epoch + 1}:\n")
                f.write(f"  val_loss: {avg_val_loss:.6f}\n")
                f.write(f"  loss: {avg_train_loss:.6f}\n")
                if dirichlet_gamma != 0 or gamma_sigma != 0:
                    f.write(f"  val_loss_pure: {avg_val_loss - avg_val_reg - avg_val_sigma_reg:.6f}\n")
                    f.write(f"  loss_pure: {avg_train_loss - avg_train_reg - avg_train_sigma_reg:.6f}\n")
                if dirichlet_gamma != 0:
                    f.write(f"  val_reg: {avg_val_reg:.6f}\n")
                    f.write(f"  reg: {avg_train_reg:.6f}\n")
                if gamma_sigma != 0:
                    f.write(f"  val_sigma_reg: {avg_val_sigma_reg:.6f}\n")
                    f.write(f"  sigma_reg: {avg_train_sigma_reg:.6f}\n")
                f.write(f"  lr: {current_lr:.6f}\n")

            # CRITICAL: Reshuffle batch order at end of epoch (TEAM's fit_generator does this automatically)
            log_random_checkpoint(
                losses_filepath, f"Full-Model Epoch {epoch+1} Before on_epoch_end"
            )

            train_generator.on_epoch_end()
            validation_generator.on_epoch_end()

            log_random_checkpoint(
                losses_filepath, f"Full-Model Epoch {epoch+1} After on_epoch_end"
            )

            if epoch < 2:
                log_random_checkpoint(
                    losses_filepath, f"Full-Model Epoch {epoch+1} End"
                )

        import pickle

        pickle.dump(
            history,
            open(os.path.join(training_params["weight_path"], "hist.pkl"), "wb"),
        )

        full_model_monitor.save_final_plot(
            os.path.join(
                training_params["weight_path"],
                f"full_model_final_{int(time.time())}.png",
            )
        )

        print(
            f"Step 5: Full model training complete for ensemble member {ens_id + 1 if ensemble > 1 else '(single model)'}!"
        )

    hparams = {k: v for k, v in training_params.items() if isinstance(v, (int, float, str, bool))}
    hparams.update({f'model_{k}': v for k, v in config.get('model_params', {}).items() if isinstance(v, (int, float, str, bool))})
    tb_writer.add_hparams(hparams, {'best_val_loss': best_val_loss})
    tb_writer.close()
