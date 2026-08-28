# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
"""Publication-quality training-curve figure for the TEAM_pytorch Chile model.

Usage:
"""

import argparse
import os
import struct

import numpy as np


# ---------------------------------------------------------------------------

def _iter_tfevents(path):
    """Yield ``Event`` protobufs from one tfevents file, no CRC verification.
    """
    from tensorboard.compat.proto.event_pb2 import Event
    with open(path, "rb") as fh:
        while True:
            header = fh.read(12)  # 8 B length + 4 B length CRC
            if len(header) < 12:
                return
            length = struct.unpack("<Q", header[:8])[0]
            record = fh.read(length)
            if len(record) < length:
                return
            fh.read(4)  # data CRC, discarded
            event = Event()
            try:
                event.ParseFromString(record)
            except Exception:
                continue
            yield event


def _scalar_from_value(value):
    """Extract a single float from a ``summary.value``, or ``None``.
    """
    if value.HasField("simple_value"):
        return float(value.simple_value)
    if value.HasField("tensor"):
        t = value.tensor
        if len(t.float_val):
            return float(t.float_val[0])
        if len(t.double_val):
            return float(t.double_val[0])
        if t.tensor_content:
            from tensorboard.compat.proto.types_pb2 import (
                DT_FLOAT, DT_DOUBLE, DT_INT32, DT_INT64,
            )
            dtype_map = {
                DT_FLOAT: np.float32, DT_DOUBLE: np.float64,
                DT_INT32: np.int32, DT_INT64: np.int64,
            }
            dtype = dtype_map.get(t.dtype)
            if dtype is not None:
                arr = np.frombuffer(t.tensor_content, dtype=dtype)
                if arr.size:
                    return float(arr.flat[0])
    return None


def _read_dir_scalar(dirpath, wanted_tag):
    """Walk every ``events.out.tfevents.*`` file in ``dirpath`` and return
    (steps, values) numpy arrays for one scalar tag."""
    steps, values = [], []
    if not os.path.isdir(dirpath):
        return np.array([]), np.array([])
    for fname in sorted(os.listdir(dirpath)):
        if not fname.startswith("events.out.tfevents."):
            continue
        fpath = os.path.join(dirpath, fname)
        for event in _iter_tfevents(fpath):
            if not event.HasField("summary"):
                continue
            for value in event.summary.value:
                if value.tag != wanted_tag:
                    continue
                v = _scalar_from_value(value)
                if v is not None:
                    steps.append(int(event.step))
                    values.append(v)
    return np.array(steps), np.array(values)


def load_run(logdir):
    """Read TEAM_pytorch tensorboard scalars and return a flat dict.
    """
    out = {}

    for tag in ["single_station/lr", "full_model/lr"]:
        out[tag] = _read_dir_scalar(logdir, tag)

    subdir_specs = [
        ("single_station_loss_train", "single_station/loss"),
        ("single_station_loss_val",   "single_station/loss"),
        ("full_model_loss_train",     "full_model/loss"),
        ("full_model_loss_val",       "full_model/loss"),
    ]
    for sub, tag in subdir_specs:
        out[sub] = _read_dir_scalar(os.path.join(logdir, sub), tag)
    return out


def save_dump(data, path):
    """Save the data dict from ``load_run`` to a small NPZ file.
    """
    flat = {}
    for k, (steps, values) in data.items():
        safe_key = k.replace("/", "__")
        if len(steps):
            flat[safe_key] = np.column_stack([steps, values])
        else:
            flat[safe_key] = np.empty((0, 2))
    np.savez(path, **flat)


def load_dump(path):
    """Reconstruct the data dict from an NPZ file written by ``save_dump``.
    """
    npz = np.load(path)
    out = {}
    for safe_key in npz.files:
        arr = npz[safe_key]
        key = safe_key.replace("__", "/")
        if arr.size == 0:
            out[key] = (np.array([]), np.array([]))
        else:
            out[key] = (arr[:, 0].astype(int), arr[:, 1])
    return out


# ---------------------------------------------------------------------------

def paper_training_curves(
    data, output_dir, warmup_epochs_full=3,
    title="Training curves — Chile 2014 test-split model",
    layout="phases",
):
    """Render the training-curves figure into ``output_dir``.
    """
    if layout not in ("phases", "concat"):
        raise ValueError(f"unknown layout {layout!r}; use 'phases' or 'concat'")
    if layout == "phases":
        return _curves_phases(data, output_dir, warmup_epochs_full, title)
    return _curves_concat(data, output_dir, warmup_epochs_full, title)


def _phase_panels(data):
    """Unpack the six scalars into two per-phase bundles."""
    return [
        dict(name="Phase 1 — single-station pretraining",
             tr=data["single_station_loss_train"],
             va=data["single_station_loss_val"],
             lr=data["single_station/lr"],
             warmup=False),
        dict(name="Phase 2 — full multi-station model",
             tr=data["full_model_loss_train"],
             va=data["full_model_loss_val"],
             lr=data["full_model/lr"],
             warmup=True),
    ]


def _fix_narrow_log_axis(ax, min_decades=2.0):
    """Guarantee at least two labelled powers of ten on a log y-axis.
    """
    lo, hi = ax.get_ylim()
    if lo <= 0 or hi <= 0:
        return
    if np.log10(hi / lo) >= min_decades:
        return
    ax.set_ylim(10.0 ** np.floor(np.log10(lo)),
                10.0 ** np.ceil(np.log10(hi)))


def _curves_phases(data, output_dir, warmup_epochs_full, title):
    """2x2 layout: one column per phase, loss over learning rate."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from paper_figures import PAPER_RC, PALETTE, COL2, _save_pdf_png

    phases = _phase_panels(data)

    def _xmax(arr):
        return int(arr[0].max()) if len(arr[0]) else 0

    widths = [max(_xmax(ph["tr"]), _xmax(ph["va"]), _xmax(ph["lr"]), 1)
              for ph in phases]

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(
            2, 2,
            figsize=(COL2, 4.5),
            constrained_layout=True,
            gridspec_kw={"height_ratios": [2.2, 1], "width_ratios": widths},
        )
        c_train, c_val = PALETTE[0], PALETTE[1]

        for col, ph in enumerate(phases):
            ax_loss, ax_lr = axes[0, col], axes[1, col]

            if len(ph["tr"][0]):
                ax_loss.plot(ph["tr"][0], ph["tr"][1], color=c_train, lw=1.2,
                             label="train")
            if len(ph["va"][0]):
                ax_loss.plot(ph["va"][0], ph["va"][1], color=c_val, lw=1.2,
                             ls="--", label="val")

            handles, labels = ax_loss.get_legend_handles_labels()
            xs, ys = ph["va"]
            if len(xs):
                i = int(np.argmin(ys))
                ax_loss.plot(xs[i], ys[i], marker="*", color=c_val,
                             markersize=11, markeredgecolor="black",
                             markeredgewidth=0.5, zorder=6, linestyle="None")
                n_total = _xmax(ph["tr"]) or _xmax(ph["va"])
                lbl = f"best val · ep {int(xs[i])}/{n_total}\nval {ys[i]:.3f}"
                t_steps, t_vals = ph["tr"]
                if len(t_steps):
                    j = np.where(t_steps == xs[i])[0]
                    if len(j):
                        lbl += f", train {t_vals[j[0]]:.3f}"
                handles.append(Line2D([], [], marker="*", color=c_val,
                                      markersize=11, markeredgecolor="black",
                                      markeredgewidth=0.5, linestyle="None"))
                labels.append(lbl)

            ax_loss.set_title(ph["name"], fontsize=8.5)
            ax_loss.legend(handles, labels, loc="upper right", fontsize=6.5,
                           framealpha=0.9, edgecolor="gray", handlelength=1.4)

            if len(ph["lr"][0]):
                ax_lr.plot(ph["lr"][0], ph["lr"][1], color=c_train, lw=1.0,
                           drawstyle="steps-post")
            ax_lr.set_yscale("log")
            ax_lr.set_xlabel("epoch")

            if ph["warmup"] and warmup_epochs_full > 0 and len(ph["lr"][0]):
                ax_lr.axvspan(0, warmup_epochs_full, color="#E69F00",
                              alpha=0.25, lw=0)
                ax_lr.axvline(warmup_epochs_full, color="#E69F00", lw=0.8)
                ax_lr.text(warmup_epochs_full * 0.5, 0.06, "warmup",
                           transform=ax_lr.get_xaxis_transform(),
                           fontsize=6.5, ha="center", va="bottom",
                           color="#8a5a00",
                           bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                     ec="#E69F00", lw=0.6, alpha=0.9))

            for ax in (ax_loss, ax_lr):
                for sp in ("top", "right"):
                    ax.spines[sp].set_visible(False)
                ax.grid(True, alpha=0.25, lw=0.4)

            _fix_narrow_log_axis(ax_lr)

        axes[0, 0].set_ylabel("loss")
        axes[1, 0].set_ylabel("learning rate")

        fig.suptitle(title, fontsize=9.5, fontweight="bold")
        _save_pdf_png(fig, output_dir, "fig_training_curves")


def _curves_concat(data, output_dir, warmup_epochs_full, title):
    """2x1 alternative: both phases on one cumulative epoch axis."""
    import matplotlib.pyplot as plt

    from paper_figures import PAPER_RC, PALETTE, COL2, _save_pdf_png

    p1_tr = data["single_station_loss_train"]
    p1_va = data["single_station_loss_val"]
    p2_tr = data["full_model_loss_train"]
    p2_va = data["full_model_loss_val"]
    p1_lr = data["single_station/lr"]
    p2_lr = data["full_model/lr"]

    def _xmax(arr):
        return int(arr[0].max()) if len(arr[0]) else 0
    n_p1 = max(_xmax(p1_tr), _xmax(p1_va), _xmax(p1_lr))

    with plt.rc_context(PAPER_RC):
        fig, (ax_loss, ax_lr) = plt.subplots(
            2, 1,
            figsize=(COL2, 4.5),
            sharex=True,
            constrained_layout=True,
            gridspec_kw={"height_ratios": [2.2, 1]},
        )
        c1, c2 = PALETTE[0], PALETTE[1]

        # ---- Top: loss curves ------------------------------------------
        if len(p1_tr[0]):
            ax_loss.plot(p1_tr[0], p1_tr[1], color=c1, lw=1.2,
                         label="Phase 1 train")
        if len(p1_va[0]):
            ax_loss.plot(p1_va[0], p1_va[1], color=c1, lw=1.2, ls="--",
                         label="Phase 1 val")
        if len(p2_tr[0]):
            ax_loss.plot(p2_tr[0] + n_p1, p2_tr[1], color=c2, lw=1.2,
                         label="Phase 2 train")
        if len(p2_va[0]):
            ax_loss.plot(p2_va[0] + n_p1, p2_va[1], color=c2, lw=1.2, ls="--",
                         label="Phase 2 val")

        for (xs, ys), color, offset in [(p1_va, c1, 0), (p2_va, c2, n_p1)]:
            if len(xs):
                i = int(np.argmin(ys))
                ax_loss.plot(xs[i] + offset, ys[i], marker="*",
                             color=color, markersize=10,
                             markeredgecolor="black", markeredgewidth=0.4,
                             zorder=6, linestyle="None")

        for ax in (ax_loss, ax_lr):
            ax.axvline(n_p1, color="gray", ls="--", lw=0.6, alpha=0.7,
                       zorder=2)

        p2_xmax = _xmax(p2_tr) if len(p2_tr[0]) else _xmax(p2_lr)
        ax_loss.text(n_p1 * 0.5, 1.02, "Phase 1: single-station",
                     transform=ax_loss.get_xaxis_transform(),
                     fontsize=7, ha="center", va="bottom", color="#555")
        ax_loss.text(n_p1 + p2_xmax * 0.5, 1.02, "Phase 2: full model",
                     transform=ax_loss.get_xaxis_transform(),
                     fontsize=7, ha="center", va="bottom", color="#555")

        ax_loss.set_ylabel("loss")
        ax_loss.legend(loc="upper right", fontsize=7,
                       framealpha=0.9, edgecolor="gray", handlelength=1.6)

        # ---- Bottom: learning-rate -------------------------------------
        if len(p1_lr[0]):
            ax_lr.plot(p1_lr[0], p1_lr[1], color=c1, lw=1.0,
                       drawstyle="steps-post")
        if len(p2_lr[0]):
            ax_lr.plot(p2_lr[0] + n_p1, p2_lr[1], color=c2, lw=1.0,
                       drawstyle="steps-post")

        if warmup_epochs_full > 0 and len(p2_lr[0]):
            ax_lr.axvspan(n_p1, n_p1 + warmup_epochs_full,
                          color="#888", alpha=0.18, lw=0)
            ax_lr.text(n_p1 + warmup_epochs_full / 2.0, 0.95, "warmup",
                       transform=ax_lr.get_xaxis_transform(),
                       fontsize=6.5, ha="center", va="top", color="#444")

        ax_lr.set_yscale("log")
        ax_lr.set_ylabel("learning rate")
        ax_lr.set_xlabel("epoch (cumulative)")

        for ax in (ax_loss, ax_lr):
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.grid(True, alpha=0.25, lw=0.4)

        fig.suptitle(title, fontsize=9.5, fontweight="bold")
        _save_pdf_png(fig, output_dir, "fig_training_curves")


def _run_root(logdir):
    """``<run>/tensorboard`` → ``<run>``."""
    return os.path.dirname(logdir.rstrip("/"))


def _default_dump_path(logdir):
    """Default scalars dump location: ``<run>/training_scalars.npz``."""
    return os.path.join(_run_root(logdir), "training_scalars.npz")


def _default_output_dir(run_root):
    """Default figure output: ``<run>/evaluation/test/metrics/paper``."""
    return os.path.join(run_root, "evaluation", "test", "metrics", "paper")


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--tensorboard_logdir", default=None,
                    help="""Path to the run's tensorboard/ folder. Exactly one
                         of --tensorboard_logdir or --from_dump is required.""")
    ap.add_argument("--from_dump", default=None, metavar="PATH",
                    help="""Load scalars from this NPZ instead of reading
                         tensorboard (no tensorboard import). Use this for
                         the plotting step if the env with tensorboard has a
                         broken matplotlib.""")
    ap.add_argument("--dump_to", default=None, metavar="PATH",
                    help="""When reading tensorboard, save the scalars to this
                         NPZ for later reuse. Defaults to
                         <run>/training_scalars.npz (i.e. inside the model
                         folder, not /tmp).""")
    ap.add_argument("--dump_only", action="store_true",
                    help="""Skip plotting; just read tensorboard and write the
                         NPZ. Useful when matplotlib is broken in the env
                         that has tensorboard.""")
    ap.add_argument("--output_dir", default=None,
                    help="""Where to save the figure (PDF+PNG). Defaults to the
                         run's evaluation/test/metrics/paper/.""")
    ap.add_argument("--warmup_epochs_full", type=int, default=3,
                    help="""Phase-2 warmup length (epochs), for the shaded
                         region in the LR panel.""")
    ap.add_argument("--title",
                    default="Training curves — Chile 2014 test-split model",
                    help="Figure suptitle.")
    ap.add_argument("--layout", choices=("phases", "concat"), default="phases",
                    help="""phases (default) = 2x2, one column per training
                         phase, the manuscript figure. concat = 2x1 on a
                         single cumulative epoch axis.""")
    args = ap.parse_args()

    if args.from_dump and args.tensorboard_logdir:
        ap.error("pass only one of --tensorboard_logdir or --from_dump, "
                 "not both.")

    if args.from_dump:
        data = load_dump(args.from_dump)
        run_root = os.path.dirname(args.from_dump)
        out_dir = args.output_dir or _default_output_dir(run_root)
    else:
        if not args.tensorboard_logdir:
            ap.error("either --tensorboard_logdir or --from_dump is "
                     "required.")
        data = load_run(args.tensorboard_logdir)
        dump_target = args.dump_to or _default_dump_path(
            args.tensorboard_logdir)
        os.makedirs(os.path.dirname(dump_target), exist_ok=True)
        save_dump(data, dump_target)
        print(f"Dumped scalars to {dump_target}")
        if args.dump_only:
            return
        out_dir = args.output_dir or _default_output_dir(
            _run_root(args.tensorboard_logdir))

    os.makedirs(out_dir, exist_ok=True)
    paper_training_curves(
        data, out_dir,
        warmup_epochs_full=args.warmup_epochs_full,
        title=args.title,
        layout=args.layout,
    )


if __name__ == "__main__":
    main()
