# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
""" scenario figure for the M8.2 Iquique mainshock (TEAM_pytorch).

Renders one row of seven map panels (cutout times t = 0.5, 1, 2, 4, 8, 16,
25 s after the first network P-arrival), each showing TEAM_pytorch' predicted
warning-level surface on a 120 x 120 lat/lon grid plus the recording
stations coloured by their full-trace recorded PGA. 

Usage:

    python paper_scenario_iquique.py \
      --config configs/chile_pga.json \
      --checkpoint_dir experiments/<run>/ \
      --output_dir   experiments/<run>/evaluation/test/metrics/paper/
"""

import argparse
import os
import sys
import json

import numpy as np
import pandas as pd
import h5py
import torch
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
from scipy.stats import norm
from scipy.ndimage import median_filter, gaussian_filter

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), "src", "utils"))

from evaluate_strict import load_pytorch_model_debug  # noqa: E402
from utils.util import generator_from_config  # noqa: E402
from paper_figures import PAPER_RC, _save_pdf_png  # noqa: E402

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from matplotlib import patheffects as pe
    HAS_CARTOPY = True
except Exception:
    HAS_CARTOPY = False
    from matplotlib import patheffects as pe


# ---- inference -----------------------------------------------------------

def predict_grid_one_cutout(model, generator, grid_coords, n_pga_targets,
                            no_event_token, target_mode="packed"):
    """Run model on one cutout with grid_coords swapped in as PGA targets.
    """
    batch = generator[0]
    inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
    waveforms, station_coords, pga_input = inputs[:3]
    waveforms = np.asarray(waveforms)[:1]
    station_coords = np.asarray(station_coords)[:1]

    n_targets = grid_coords.shape[0]


    if target_mode == "isolated":
        coords = np.zeros((n_targets, n_pga_targets, 3), dtype=np.float64)
        coords[:, 0, :] = grid_coords
        coords = generator.location_transformation(coords)
        n_chunks = n_targets
    elif target_mode == "packed":
        pad = (-n_targets) % n_pga_targets
        if pad:
            grid_padded = np.concatenate(
                [grid_coords, np.zeros((pad, 3))], axis=0)
        else:
            grid_padded = grid_coords
        coords = grid_padded.reshape((-1, n_pga_targets, 3))
        coords = generator.location_transformation(coords)
        n_chunks = coords.shape[0]
    else:
        raise ValueError(f"unknown target_mode {target_mode!r}")

    device = next(model.parameters()).device
    chunk_bs = 64 if target_mode == "isolated" else 8
    model.eval()
    out_chunks = []
    with torch.no_grad():
        for s in range(0, n_chunks, chunk_bs):
            e = min(s + chunk_bs, n_chunks)
            bs_now = e - s
            tin = [
                torch.as_tensor(
                    np.repeat(waveforms, bs_now, axis=0),
                    dtype=torch.float32, device=device),
                torch.as_tensor(
                    np.repeat(station_coords, bs_now, axis=0),
                    dtype=torch.float32, device=device),
                torch.as_tensor(coords[s:e], dtype=torch.float32, device=device),
            ]
            out = model(tin)
            pga_out = out[-1] if isinstance(out, (list, tuple)) else out
            if target_mode == "isolated":
                out_chunks.append(pga_out[:, 0].detach().cpu().numpy())
            else:
                out_chunks.append(pga_out.detach().cpu().numpy())

    pga_pred = np.concatenate(out_chunks, axis=0)
    if target_mode == "packed":
        pga_pred = pga_pred.reshape((-1,) + pga_pred.shape[2:])
        pga_pred = pga_pred[:n_targets]
    return pga_pred


# ---- banded warning levels ----------------------------------------------

def warning_bands(mdn, thresholds_log, alphas):
    """For each grid point return the highest threshold index (1..len)
    where P(PGA >= thr) >= alpha[thr]; 0 if no warning."""
    w = mdn[..., 0]
    mu = mdn[..., 1]
    sigma = np.clip(mdn[..., 2], 1e-4, None)
    bands = np.zeros(mdn.shape[0], dtype=int)
    for j, (log_thr, alpha) in enumerate(zip(thresholds_log, alphas), 1):
        p = (w * (1 - norm.cdf((log_thr - mu) / sigma))).sum(axis=-1)
        bands[p >= alpha] = j
    return bands


def warning_log_thr(mdn, thresholds_log, alphas, floor=-10.0):
    """Continuous log10(PGA) value matching the highest crossed threshold.
    Returns a value safely BELOW the smallest threshold when no warning,
    so contourf with extend='max' can paint everything correctly.
    Mirrors TEAM's ScenarioDeepModel.predict (thresholds
    branch): pga_pred_cond[prob > alpha] = threshold."""
    w = mdn[..., 0]
    mu = mdn[..., 1]
    sigma = np.clip(mdn[..., 2], 1e-4, None)
    out = np.full(mdn.shape[0], floor, dtype=float)
    for log_thr, alpha in zip(thresholds_log, alphas):
        p = (w * (1 - norm.cdf((log_thr - mu) / sigma))).sum(axis=-1)
        out[p >= alpha] = log_thr
    return out


def warning_log_thr_prob_smoothed(mdn, thresholds_log, alphas, grid_shape,
                                  prob_sigma=1.0, floor=-10.0):
    """Like warning_log_thr but Gaussian-smooths the per-threshold
    probability surface BEFORE alpha gating. Median-filtering the
    discrete class map can only grow/shrink blocks; smoothing the
    continuous probabilities first gives genuinely softer boundaries
    at borderline-alpha regions.
    """
    n_lat, n_lon = grid_shape
    w = mdn[..., 0]
    mu = mdn[..., 1]
    sigma = np.clip(mdn[..., 2], 1e-4, None)
    out = np.full(mdn.shape[0], floor, dtype=float)
    for log_thr, alpha in zip(thresholds_log, alphas):
        p = (w * (1 - norm.cdf((log_thr - mu) / sigma))).sum(axis=-1)
        p2d = p.reshape(n_lat, n_lon)
        p2d = gaussian_filter(p2d, sigma=prob_sigma, mode="nearest")
        out[p2d.ravel() >= alpha] = log_thr
    return out


def exceedance_prob(mdn, log_thr):
    """P(PGA >= log_thr) per grid point — continuous, no alpha gating."""
    w = mdn[..., 0]
    mu = mdn[..., 1]
    sigma = np.clip(mdn[..., 2], 1e-4, None)
    return (w * (1 - norm.cdf((log_thr - mu) / sigma))).sum(axis=-1)


def continuous_log_pga(mdn, alpha, n_iter=14, floor=-10.0, ceil=10.0):

    w = mdn[..., 0]
    mu = mdn[..., 1]
    sigma = np.clip(mdn[..., 2], 1e-4, None)
    lo = np.full(mdn.shape[0], floor, dtype=float)
    hi = np.full(mdn.shape[0], ceil, dtype=float)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        prob = (w * (1 - norm.cdf((mid[:, None] - mu) / sigma))).sum(axis=-1)
        lo = np.where(prob > alpha, mid, lo)
        hi = np.where(prob <= alpha, mid, hi)
    return lo


# ---- plotting ------------------------------------------------------------

def _make_cmap_norm(bounds_log):
    """Inferno-style segmented palette matching the original Fukushima
    figure: black (0) → purple → magenta → orange → yellow."""
    colors = ["#000004", "#3B0F70", "#8C2981", "#DE4968",
              "#FE9F6D", "#FCFDBF"]
    cmap = mcolors.ListedColormap(colors)
    norm_obj = mcolors.BoundaryNorm(bounds_log, cmap.N)
    return cmap, norm_obj


def _draw_row_panel(ax, row, t, panel_idx, n_cols,
                    bounds_log, cmap, norm_obj):
    """Render one (event, cutout) panel into ax."""
    surf = row["grid_thr"][t]
    kwargs = dict(
        cmap=cmap, norm=norm_obj,
        levels=bounds_log - 1e-3, extend="max",
    )
    if HAS_CARTOPY:
        kwargs["transform"] = ccrs.PlateCarree()
    ax.contourf(row["lon_vec"], row["lat_vec"], surf, **kwargs)

    if HAS_CARTOPY:
        ocean = cfeature.NaturalEarthFeature(
            "physical", "ocean", "10m",
            edgecolor="none", facecolor="white")
        ax.add_feature(ocean, zorder=4)
        ax.coastlines("10m", lw=0.7, color="#222222", zorder=4.5)
        ax.add_feature(cfeature.BORDERS, lw=0.3, alpha=0.5,
                       edgecolor="#444444", zorder=4.5)
        ax.set_extent(row["extent"], crs=ccrs.PlateCarree())
    else:
        ext = row["extent"]
        ax.set_xlim(ext[0], ext[1])
        ax.set_ylim(ext[2], ext[3])
        ax.set_aspect("equal")

    station = row["station"]
    sc_kwargs = dict(c=station["pga_log_ms2"], cmap=cmap,
                     norm=norm_obj, s=55, marker="^",
                     edgecolor="white", linewidth=0.7, zorder=5)
    if HAS_CARTOPY:
        sc_kwargs["transform"] = ccrs.PlateCarree()
    ax.scatter(station["lon"], station["lat"], **sc_kwargs)

    ev = row["event"]
    ev_kwargs = dict(marker="x", color="black", s=110,
                     linewidths=2.0, zorder=6)
    if HAS_CARTOPY:
        ev_kwargs["transform"] = ccrs.PlateCarree()
    ev_sc = ax.scatter([ev["lon"]], [ev["lat"]], **ev_kwargs)
    ev_sc.set_path_effects([
        pe.Stroke(linewidth=3.5, foreground="white"),
        pe.Normal(),
    ])

    ax.text(0.03, 0.97, f"t = {t:g} s", transform=ax.transAxes,
            ha="left", va="top", fontsize=10, color="white",
            bbox=dict(boxstyle="round,pad=0.2", fc="black",
                      ec="none", alpha=0.7))

    if panel_idx == n_cols - 1:
        callouts = row.get("callouts", {})
        for st_name, label in callouts.items():
            if st_name not in station["name"]:
                continue
            k = station["name"].index(st_name)
            txt_kwargs = dict(
                fontsize=8.0, color="black",
                ha="left", va="center",
                bbox=dict(boxstyle="round,pad=0.15",
                          fc="white", ec="#444444",
                          lw=0.3, alpha=0.9),
                zorder=7,
            )
            if HAS_CARTOPY:
                txt_kwargs["transform"] = ccrs.PlateCarree()
            ax.annotate(
                label,
                xy=(station["lon"][k], station["lat"][k]),
                xytext=(8, 0), textcoords="offset points",
                **txt_kwargs,
            )


_INSET_CORNERS = {
    "lr": [0.76, 0.00, 0.24, 0.28],
    "ur": [0.76, 0.72, 0.24, 0.28],
    "ll": [0.00, 0.00, 0.24, 0.28],
}


def _add_chile_inset(main_ax, ev_lat, ev_lon, panel_extent, corner="lr"):
    """Locator inset: Chile (highlighted) with neighbours for context,
    showing the panel extent box and epicentre location.
    """
    try:
        import cartopy.io.shapereader as shpreader
        import shapely.geometry as sgeom
        from matplotlib.patches import Rectangle

        ax_ins = main_ax.inset_axes(_INSET_CORNERS.get(corner,
                                                       _INSET_CORNERS["lr"]))
        lon0, lon1, lat0, lat1 = -76, -63, -46, -16
        ax_ins.set_xlim(lon0, lon1)
        ax_ins.set_ylim(lat0, lat1)
        ax_ins.set_facecolor("#a8d0e6")
        for spine in ax_ins.spines.values():
            spine.set_linewidth(0.6)
            spine.set_edgecolor("#333333")
        ax_ins.tick_params(left=False, bottom=False,
                           labelleft=False, labelbottom=False)

        bounds_box = sgeom.box(lon0, lat0, lon1, lat1)
        _country_colors = {
            "Chile":     "#c8a96e",
            "Peru":      "#ddd5bb",
            "Bolivia":   "#ddd5bb",
            "Argentina": "#ddd5bb",
        }
        shpfile = shpreader.natural_earth("110m", "cultural",
                                          "admin_0_countries")
        for rec in shpreader.Reader(shpfile).records():
            name = rec.attributes.get("NAME_EN", "")
            if name not in _country_colors:
                continue
            clip = rec.geometry.intersection(bounds_box)
            if clip.is_empty:
                continue
            polys = (list(clip.geoms)
                     if clip.geom_type.startswith("Multi") else [clip])
            lw = 0.6 if name == "Chile" else 0.2
            for poly in polys:
                if poly.geom_type != "Polygon":
                    continue
                xs, ys = poly.exterior.xy
                ax_ins.fill(xs, ys, color=_country_colors[name],
                            lw=lw, edgecolor="#666666", zorder=1)

        lo, hi, la, lb = panel_extent
        lo_c = max(lo, lon0); hi_c = min(hi, lon1)
        la_c = max(la, lat0); lb_c = min(lb, lat1)
        if hi_c > lo_c and lb_c > la_c:
            ax_ins.add_patch(Rectangle(
                (lo_c, la_c), hi_c - lo_c, lb_c - la_c,
                lw=0.9, edgecolor="crimson", facecolor="none", zorder=3,
            ))
        ax_ins.plot(ev_lon, ev_lat, "*", color="crimson", ms=5,
                    mec="black", mew=0.3, zorder=4)
    except Exception:
        pass


def _draw_row_panel_team(ax, row, t, panel_idx, n_cols,
                         bounds_log, cmap, norm_obj):
    """TEAM-exact rendering — mirrors TEAM's plot_pga_on_map
    and ScenarioPlot.plot() with no modification:
    """
    surf = row["grid_thr"][t]
    lon_vec = row["lon_vec"]
    lat_vec = row["lat_vec"]
    ext = row["extent"]
    lon_min, lon_max, lat_min, lat_max = ext

    cf_kwargs = dict(cmap=cmap, norm=norm_obj,
                     levels=bounds_log - 1e-3, extend="max")
    if HAS_CARTOPY:
        cf_kwargs["transform"] = ccrs.PlateCarree()
    ax.contourf(lon_vec, lat_vec, surf, **cf_kwargs)

    if HAS_CARTOPY:
        ocean = cfeature.NaturalEarthFeature(
            "physical", "ocean", "50m",
            edgecolor=(0, 0, 0, 0), facecolor="w")
        ax.add_feature(ocean, zorder=100)
        ax.coastlines("10m", zorder=101)
        ax.set_extent(ext, crs=ccrs.PlateCarree())
    else:
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)

    station = row["station"]
    sc_kwargs = dict(c=station["pga_log_ms2"], cmap=cmap, norm=norm_obj,
                     s=55, marker="^",
                     edgecolor="white", linewidth=0.5, zorder=102)
    if HAS_CARTOPY:
        sc_kwargs["transform"] = ccrs.PlateCarree()
    sc = ax.scatter(station["lon"], station["lat"], **sc_kwargs)
    sc.set_path_effects([pe.withStroke(linewidth=1.8, foreground="black"),
                         pe.Normal()])

    ev = row["event"]
    star_kwargs = dict(marker="*", s=280,
                       facecolor=(1.0, 0.95, 0.0),
                       edgecolor="black", linewidth=0.8, zorder=103)
    if HAS_CARTOPY:
        star_kwargs["transform"] = ccrs.PlateCarree()
    ax.scatter([ev["lon"]], [ev["lat"]], **star_kwargs)

    pp_arr = station.get("p_picks")
    if pp_arr is not None:
        pp_np = np.asarray(pp_arr)
        valid_pp = np.where(pp_np > 0, pp_np, np.inf)
        first_idx = int(np.argmin(valid_pp))
        if np.isfinite(valid_pp[first_idx]):
            _fp_xy = ([station["lon"][first_idx]], [station["lat"][first_idx]])
            _fp_tr = {"transform": ccrs.PlateCarree()} if HAS_CARTOPY else {}
            ax.scatter(*_fp_xy, facecolor="none", edgecolor="black",
                       linewidth=3.0, s=230, marker="o", zorder=103, **_fp_tr)
            ax.scatter(*_fp_xy, facecolor="none", edgecolor="white",
                       linewidth=1.5, s=160, marker="o", zorder=104, **_fp_tr)

    px = lon_min + 0.02 * (lon_max - lon_min)
    py = lat_max - 0.02 * (lat_max - lat_min)
    tl_kwargs = dict(color="k", ha="left", va="top", zorder=106, fontsize=10.5)
    if HAS_CARTOPY:
        tl_kwargs["transform"] = ccrs.PlateCarree()
    ax.text(px, py, f"t = {t:g} s", **tl_kwargs)

    if panel_idx == 0:
        fx = (ev["lon"] - lon_min) / max(lon_max - lon_min, 1e-9)
        fy = (ev["lat"] - lat_min) / max(lat_max - lat_min, 1e-9)
        corner = "ur" if (fx > 0.62 and fy < 0.38) else "lr"
        _add_chile_inset(ax, ev["lat"], ev["lon"], ext, corner=corner)

    if HAS_CARTOPY:
        gl = ax.gridlines(draw_labels=True, linewidth=0.3,
                          color="#888888", alpha=0.3)
        gl.top_labels = False
        gl.right_labels = False
        gl.left_labels = (panel_idx == 0)
        gl.bottom_labels = True
        gl.xlocator = mticker.MultipleLocator(0.5)
        gl.ylocator = mticker.MultipleLocator(1.0)
        gl.xlabel_style = {"size": 8.5}
        gl.ylabel_style = {"size": 8.5}
    else:
        ax.tick_params(axis="both", labelsize=8.5)


def plot_scenario_team(rows, output_dir, cutouts, thresholds_pctg,
                       title, stem="fig_scenario"):
    """Render the warning-surface scenario figure with TEAM-exact styling.
    """
    bounds_log = np.log10(np.array([1e-9, 1, 2, 5, 10, 20, 100]) / 100 * 9.81)
    cmap, norm_obj = _make_cmap_norm(bounds_log)

    n_rows = len(rows)
    n_cols = len(cutouts)

    with plt.rc_context(PAPER_RC):
        figsize = (2.6 * n_cols + 1.5, 3.2 * n_rows)
        subplot_kw = {"projection": ccrs.PlateCarree()} if HAS_CARTOPY else {}
        fig, axs = plt.subplots(
            n_rows, n_cols, figsize=figsize, constrained_layout=True,
            subplot_kw=subplot_kw, squeeze=False,
        )

        for r, row in enumerate(rows):
            for c, t in enumerate(cutouts):
                ax = axs[r, c]
                ax.set_aspect("auto")
                _draw_row_panel_team(ax, row, t, c, n_cols,
                                     bounds_log, cmap, norm_obj)

            label = row.get("row_label", "")
            if label:
                axs[r, 0].text(
                    -0.32, 0.5, label, transform=axs[r, 0].transAxes,
                    rotation=90, ha="center", va="center",
                    fontsize=10.5,
                )

        cbar = fig.colorbar(
            plt.cm.ScalarMappable(norm=norm_obj, cmap=cmap),
            ax=axs, orientation="vertical", shrink=0.95, pad=0.01,
            ticks=bounds_log,
        )
        labels = ["0"] + [f"{p:g} %g" for p in thresholds_pctg] + ["100 %g"]
        cbar.ax.set_yticklabels(labels, fontsize=9)
        cbar.ax.tick_params(labelsize=9, length=2)

        fig.suptitle(title, fontsize=12, fontweight="bold")
        _save_pdf_png(fig, output_dir, stem)


def _equalize_extents(rows):

    aspects = [(r["extent"][3] - r["extent"][2])
               / (r["extent"][1] - r["extent"][0])
               for r in rows]
    target = max(aspects)
    for r, current in zip(rows, aspects):
        if abs(current - target) < 1e-6:
            continue
        lon_min, lon_max, lat_min, lat_max = r["extent"]
        lon_span = lon_max - lon_min
        lat_span = lat_max - lat_min
        if current < target:
            new_lat = lon_span * target
            extra = (new_lat - lat_span) / 2
            lat_min -= extra
            lat_max += extra
        else:  # current > target — widen lon instead
            new_lon = lat_span / target
            extra = (new_lon - lon_span) / 2
            lon_min -= extra
            lon_max += extra
        r["extent"] = (lon_min, lon_max, lat_min, lat_max)


def plot_scenario(rows, output_dir, cutouts, thresholds_pctg,
                  title, stem="fig_scenario"):
    """Render the warning-surface scenario figure with N event rows.

    ``rows`` is a list of dicts with keys ``grid_thr``, ``station``,
    ``event``, ``extent``, ``lat_vec``, ``lon_vec``, ``row_label`` and
    optionally ``callouts``.
    """

    bounds_log = np.log10(np.array([1e-9, 1, 2, 5, 10, 20, 100]) / 100 * 9.81)
    cmap, norm_obj = _make_cmap_norm(bounds_log)

    n_rows = len(rows)
    n_cols = len(cutouts)
    def _free_aspect(ax):
        ax.set_aspect("auto")

    with plt.rc_context(PAPER_RC):
        figsize = (2.6 * n_cols + 1.5, 3.2 * n_rows)
        subplot_kw = {"projection": ccrs.PlateCarree()} if HAS_CARTOPY else {}
        fig, axs = plt.subplots(
            n_rows, n_cols, figsize=figsize, constrained_layout=True,
            subplot_kw=subplot_kw, squeeze=False,
        )

        for r, row in enumerate(rows):
            for c, t in enumerate(cutouts):
                ax = axs[r, c]
                _draw_row_panel(ax, row, t, c, n_cols,
                                bounds_log, cmap, norm_obj)
                _free_aspect(ax)

                if HAS_CARTOPY:
                    gl = ax.gridlines(draw_labels=True, linewidth=0.3,
                                      color="#888888", alpha=0.4)
                    gl.top_labels = False
                    gl.right_labels = False
                    gl.left_labels = (c == 0)
                    gl.bottom_labels = True
                    gl.xlabel_style = {"size": 6}
                    gl.ylabel_style = {"size": 6}
                else:
                    ax.tick_params(axis="both", labelsize=6)

            label = row.get("row_label", "")
            if label:
                axs[r, 0].text(
                    -0.32, 0.5, label, transform=axs[r, 0].transAxes,
                    rotation=90, ha="center", va="center",
                    fontsize=9, fontweight="bold",
                )

        cbar = fig.colorbar(
            plt.cm.ScalarMappable(norm=norm_obj, cmap=cmap),
            ax=axs, orientation="vertical", shrink=0.95, pad=0.01,
            ticks=bounds_log,
        )
        labels = ["0"] + [f"{p:g} %g" for p in thresholds_pctg] + ["100 %g"]
        cbar.ax.set_yticklabels(labels, fontsize=7)
        cbar.ax.tick_params(length=2)

        fig.suptitle(title, fontsize=9.5, fontweight="bold")
        _save_pdf_png(fig, output_dir, stem)


# ---- driver --------------------------------------------------------------

def plot_continuous_p(rows, output_dir, cutouts, title,
                      stem="fig_scenario_pcont"):
    """Multi-row continuous P(PGA > 1 %g) companion figure."""

    def _edges(x):
        m = 0.5 * (x[:-1] + x[1:])
        return np.r_[2 * x[0] - m[0], m, 2 * x[-1] - m[-1]]

    n_rows = len(rows)
    n_cols = len(cutouts)
    with plt.rc_context(PAPER_RC):
        figsize = (2.6 * n_cols + 1.5, 3.2 * n_rows)
        subplot_kw = {"projection": ccrs.PlateCarree()} if HAS_CARTOPY else {}
        fig, axs = plt.subplots(
            n_rows, n_cols, figsize=figsize, constrained_layout=True,
            subplot_kw=subplot_kw, squeeze=False,
        )
        cmap = plt.get_cmap("magma")
        im = None
        for r, row in enumerate(rows):
            lon_edges = _edges(row["lon_vec"])
            lat_edges = _edges(row["lat_vec"])
            for c, t in enumerate(cutouts):
                ax = axs[r, c]
                kwargs = dict(cmap=cmap, vmin=0, vmax=1, shading="flat")
                if HAS_CARTOPY:
                    kwargs["transform"] = ccrs.PlateCarree()
                im = ax.pcolormesh(lon_edges, lat_edges,
                                   row["grid_p1"][t], **kwargs)
                if HAS_CARTOPY:
                    ax.coastlines("10m", lw=0.6, color="#cccccc", zorder=3)
                    ax.set_extent(row["extent"], crs=ccrs.PlateCarree())
                    ax.set_aspect("auto")
                else:
                    ext = row["extent"]
                    ax.set_xlim(ext[0], ext[1])
                    ax.set_ylim(ext[2], ext[3])
                    ax.set_aspect("auto")

                sc_kwargs = dict(facecolor="none", edgecolor="white",
                                 linewidth=0.7, s=40, marker="^",
                                 zorder=5)
                if HAS_CARTOPY:
                    sc_kwargs["transform"] = ccrs.PlateCarree()
                ax.scatter(row["station"]["lon"], row["station"]["lat"],
                           **sc_kwargs)
                ev = row["event"]
                ev_kwargs = dict(marker="x", color="white", s=80,
                                 linewidths=1.5, zorder=6)
                if HAS_CARTOPY:
                    ev_kwargs["transform"] = ccrs.PlateCarree()
                ax.scatter([ev["lon"]], [ev["lat"]], **ev_kwargs)
                ax.text(0.03, 0.97, f"t = {t:g} s",
                        transform=ax.transAxes,
                        ha="left", va="top", fontsize=8, color="white",
                        bbox=dict(boxstyle="round,pad=0.2", fc="black",
                                  ec="none", alpha=0.7))

            label = row.get("row_label", "")
            if label:
                axs[r, 0].text(
                    -0.32, 0.5, label, transform=axs[r, 0].transAxes,
                    rotation=90, ha="center", va="center",
                    fontsize=9, fontweight="bold",
                )

        if im is not None:
            fig.colorbar(im, ax=axs, orientation="vertical",
                         shrink=0.95, pad=0.01,
                         label="P(PGA > 1 %g)")
        fig.suptitle(title, fontsize=9.5, fontweight="bold")
        _save_pdf_png(fig, output_dir, stem)


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--data_path", default="data/chile.hdf5")
    ap.add_argument("--event_id", default="75757",
                    help="Single event ID (legacy single-row mode).")
    ap.add_argument("--event_ids", default=None,
                    help="""Comma-separated event IDs for multi-row layout
                         (overrides --event_id when provided).""")
    ap.add_argument("--grid", type=int, default=120)
    ap.add_argument("--pad_deg", type=float, default=0.5)
    ap.add_argument("--title",
                    default="Iquique M8.2 scenario — TEAM_pytorch warning surface")
    ap.add_argument("--validate", action="store_true",
                    help="""Run a coord-range + station-prediction sanity check
                         against predictions.pkl and exit.""")
    ap.add_argument("--alpha_schemes", default="validation",
                    help="""Comma-separated list from {validation,
                         test_optimal, teamlike}. 'validation' (default): the
                         lead-time alphas chosen on the validation set by
                         alpha_validation.py [0.8, 0.8, 0.5, 0.5, 0.5].
                         'test_optimal': F1-optimal on the test set, for
                         reference [0.8, 0.9, 0.7, 0.2, 0.05]. 'teamlike':
                         TEAM-Fukushima decreasing alphas [0.6, 0.6, 0.5,
                         0.4, 0.3].""")
    ap.add_argument("--team_exact", action="store_true",
                    help="""Render with TEAM-exact visualization style (ocean
                         50m zorder=100, plain kx epicenter no path effects,
                         plain black time label, station s=50 lw=0.4). Can
                         be combined with any --alpha_schemes value. No
                         smoothing is applied (TEAM never smooths).""")
    ap.add_argument("--target_mode", default="packed",
                    choices=["packed", "isolated"],
                    help="""'packed' (default, mirrors TEAM): 15 unique grid
                         points per chunk. 'isolated': 1 real target + 14
                         zero-padded slots per chunk.""")
    ap.add_argument("--prob_sigmas", type=str, default="0,1.0",
                    help="""Comma-separated Gaussian-smoothing sigmas applied
                         to the per-threshold probability surface BEFORE
                         alpha gating (in grid cells). 0 = no smoothing.
                         Default '0,1.0' writes the raw class map AND a
                         probability-smoothed version for comparison.""")
    ap.add_argument("--median_size", type=int, default=0,
                    help="""Optional median-filter window on the discrete class
                         map AFTER thresholding (in grid cells). Off by
                         default — probability-space smoothing is the
                         preferred tool.""")
    ap.add_argument("--continuous_alphas", type=str, default="0.5",
                    help="""Comma-separated alphas for the continuous
                         (bisection) prediction mode. Each writes an
                         additional figure where the cell value is the
                         (1-alpha)-quantile of the predicted log10(PGA) —
                         smooth isoline contours instead of blocky regions.
                         Set to '' to disable.""")
    ap.add_argument("--fig_name", default=None,
                    help="""Override the output filename stem. When set, the
                         banded figure writes as '<fig_name>.{pdf,png}' and
                         the continuous figure as
                         '<fig_name>_cont{a}.{pdf,png}'. When omitted the
                         stem is auto-generated from event IDs and run
                         parameters.""")
    args = ap.parse_args()

    with open(args.config) as f:
        config = json.load(f)
    no_event_token = config["model_params"].get("no_event_token", False)
    n_pga_targets = config["model_params"]["n_pga_targets"]

    # --- load event metadata --------------------------------------------
    em_all = pd.read_hdf(args.data_path, "metadata/event_metadata")
    em_all["event_id"] = em_all["event_id"].astype(str)

    event_ids = ([s.strip() for s in args.event_ids.split(",")]
                 if args.event_ids else [args.event_id])

    def _load_event(evid):
        sel = em_all[em_all["event_id"] == evid]
        if not len(sel):
            raise SystemExit(f"event_id {evid} not in metadata")
        ev_row = sel.iloc[0]
        with h5py.File(args.data_path, "r") as f:
            g = f["data"][evid]
            wf = g["waveforms"][:]
            cs = g["coords"][:]
            pg = g["pga"][:]
            pp = g["p_picks"][:]
            sts = [s.decode() for s in g["stations"][:]]
        return ev_row, sel, wf, cs, pg, pp, sts

    ev_row0, sel0, wf0, cs0, pg0, pp0, sts0 = _load_event(event_ids[0])
    ev_data0 = {
        "waveforms": [wf0], "coords": [cs0],
        "pga":       [pg0], "p_picks": [pp0],
    }
    print(f"Loaded {len(event_ids)} event(s): {event_ids}")

    # --- model (loaded once, reused across events) ----------------------
    model = load_pytorch_model_debug(
        config, args.checkpoint_dir, weight_file=None,
        n_datasets=1, data=ev_data0, use_flexible_models=True,
    )

    cutouts = [4, 8, 16, 25]
    thresholds_g = [0.01, 0.02, 0.05, 0.1, 0.2]
    thresholds_log = np.log10(np.array(thresholds_g) * 9.81)
    alpha_table = {
        "validation":   [0.80, 0.80, 0.50, 0.50, 0.50],
        "test_optimal": [0.80, 0.90, 0.70, 0.20, 0.05],
        "teamlike":     [0.60, 0.60, 0.50, 0.40, 0.30],  # TEAM Fukushima alphas
    }
    schemes = [s.strip() for s in args.alpha_schemes.split(",")]
    bad = [s for s in schemes if s not in alpha_table]
    if bad:
        raise SystemExit(f"unknown alpha schemes: {bad}")
    prob_sigmas = [float(s.strip()) for s in args.prob_sigmas.split(",")]
    cont_alphas = ([float(s.strip()) for s in args.continuous_alphas.split(",")]
                   if args.continuous_alphas.strip() else [])
    print(f"alpha schemes:    {schemes}")
    print(f"continuous alphas:{cont_alphas}")
    print(f"prob sigmas:      {prob_sigmas}")
    print(f"median (post):    {args.median_size}")

    # ---- per-event row builder -----------------------------------------

    def _build_row(evid):
        ev_row, sel, wf, cs, pg, pp, sts = _load_event(evid)
        ev_data = {
            "waveforms": [wf], "coords": [cs],
            "pga":       [pg], "p_picks": [pp],
        }
        ev_meta = sel.reset_index(drop=True)

        st_lat, st_lon = cs[:, 0], cs[:, 1]
        lat_min = min(st_lat.min(), ev_row["latitude"]) - args.pad_deg
        lat_max = max(st_lat.max(), ev_row["latitude"]) + args.pad_deg
        lon_min = min(st_lon.min(), ev_row["longitude"]) - args.pad_deg
        lon_max = max(st_lon.max(), ev_row["longitude"]) + args.pad_deg
        extent = (lon_min, lon_max, lat_min, lat_max)

        lat_vec = np.linspace(lat_min, lat_max, args.grid)
        lon_vec = np.linspace(lon_min, lon_max, args.grid)
        LON, LAT = np.meshgrid(lon_vec, lat_vec)
        grid_coords = np.column_stack([
            LAT.ravel(), LON.ravel(),
            np.full(LAT.size, 0.1),
        ])

        print(f"\nEvent {evid}: M{ev_row['magnitude']}, "
              f"epi=({ev_row['latitude']:.3f},{ev_row['longitude']:.3f}), "
              f"n_stations={len(sts)}")

        mdn_by_t = {}    # raw MDN params per cutout — alpha-independent
        grid_p1 = {}     # continuous P(>1%g) — alpha-independent
        for t in cutouts:
            print(f"  inference @ t={t}s ...")
            gen = generator_from_config(
                config, ev_data, ev_meta, time=t, batch_size=1, pga=True,
            )
            mdn = predict_grid_one_cutout(
                model, gen, grid_coords, n_pga_targets, no_event_token,
                target_mode=args.target_mode,
            )
            mdn_by_t[t] = mdn
            p1 = exceedance_prob(mdn, thresholds_log[0])
            grid_p1[t] = p1.reshape(args.grid, args.grid)

        station = dict(lat=st_lat, lon=st_lon, name=sts, pga_log_ms2=pg,
                       p_picks=pp)
        event = dict(lat=float(ev_row["latitude"]),
                     lon=float(ev_row["longitude"]))
        ot = pd.Timestamp(ev_row["origin_time"])
        row_label = (f"M{ev_row['magnitude']:.1f}, {ev_row['depth_km']:.0f} km, "
                     f"n_st={len(sts)}\n"
                     f"{ot.strftime('%Y-%m-%d %H:%M')}")
        callouts = ({"CX.PB11": "PB11", "CX.MNMCX": "MNMCX"}
                    if evid == "75757" else {})
        return dict(
            mdn_by_t=mdn_by_t, grid_p1=grid_p1,
            station=station, event=event, extent=extent,
            lat_vec=lat_vec, lon_vec=lon_vec,
            row_label=row_label, callouts=callouts,
            grid_coords=grid_coords,  # for validation
            ev_data=ev_data, ev_meta=ev_meta, ev_row=ev_row,
            raw_coords=cs, stations=sts,
        )

    def _attach_grid_thr(row, alphas, median_size, grid_resolution,
                         prob_sigma=0.0, continuous_alpha=None):
        """Cached MDN → log10(PGA) grid for the given config.
        """
        thr_by_t = {}
        gs = (grid_resolution, grid_resolution)
        for t, mdn in row["mdn_by_t"].items():
            if continuous_alpha is not None:
                thr_flat = continuous_log_pga(mdn, alpha=continuous_alpha)
                thr_2d = thr_flat.reshape(*gs)
                if prob_sigma and prob_sigma > 0:
                    thr_2d = gaussian_filter(thr_2d, sigma=prob_sigma,
                                             mode="nearest")
            else:
                if prob_sigma and prob_sigma > 0:
                    thr_flat = warning_log_thr_prob_smoothed(
                        mdn, thresholds_log, alphas, gs,
                        prob_sigma=prob_sigma)
                else:
                    thr_flat = warning_log_thr(mdn, thresholds_log, alphas)
                thr_2d = thr_flat.reshape(*gs)
            if median_size and median_size > 1:
                thr_2d = median_filter(thr_2d, size=median_size,
                                       mode="nearest")
            thr_by_t[t] = thr_2d
        new_row = dict(row)
        new_row["grid_thr"] = thr_by_t
        return new_row

    # ---- validation (uses first event only) ----------------------------
    if args.validate:
        val_dir = os.path.join(args.output_dir, "scenarios", "validation")
        os.makedirs(val_dir, exist_ok=True)
        val_path = os.path.join(val_dir, "validation.txt")
        import sys as _sys
        class _Tee:
            def __init__(self, p):
                self.f = open(p, "w", buffering=1)
                self.s = _sys.stdout
                _sys.stdout = self
            def write(self, x):
                self.s.write(x); self.f.write(x)
            def flush(self):
                self.s.flush(); self.f.flush()
            def close(self):
                _sys.stdout = self.s; self.f.close()
        _tee = _Tee(val_path)

        evid_val = event_ids[0]
        ev_row, sel, wf, cs, pg, pp, sts = _load_event(evid_val)
        ev_data = {"waveforms": [wf], "coords": [cs],
                   "pga": [pg], "p_picks": [pp]}
        ev_meta = sel.reset_index(drop=True)

        t_val = 25.0
        gen = generator_from_config(
            config, ev_data, ev_meta, time=t_val, batch_size=1, pga=True,
        )
        batch = gen[0]
        inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
        bwf, st_meta_xform, pga_in = inputs[:3]
        st_meta_xform = np.asarray(st_meta_xform)[0]
        pga_in = np.asarray(pga_in)[0]
        active_st = st_meta_xform[(st_meta_xform != 0).any(axis=1)]
        print("\n=== VALIDATION ===")
        print(f"event_id={evid_val}, M{ev_row['magnitude']}, n_st={len(sts)}")
        print(f"raw HDF5 station coords:")
        print(f"  min: {cs.min(axis=0)} max: {cs.max(axis=0)}")
        print(f"generator metadata-path station coords (what model sees):")
        print(f"  min: {active_st.min(axis=0)} max: {active_st.max(axis=0)}")
        print(f"generator pga-target coords (first {len(sts)} active):")
        print(f"  values:\n{pga_in[:len(sts)]}")

        device = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            tin_std = [
                torch.as_tensor(np.asarray(bwf), dtype=torch.float32, device=device),
                torch.as_tensor(np.asarray(st_meta_xform)[None],
                                dtype=torch.float32, device=device),
                torch.as_tensor(pga_in[None], dtype=torch.float32, device=device),
            ]
            out_std = model(tin_std)
            pga_std = (out_std[-1] if isinstance(out_std, (list, tuple))
                       else out_std)[0, :len(sts)].cpu().numpy()
        st_grid_pred = predict_grid_one_cutout(
            model, gen, cs.copy(), n_pga_targets, no_event_token,
            target_mode=args.target_mode,
        )
        print(f"\nPer-station MDN comparison, t={t_val}s:")
        for k, name in enumerate(sts):
            mu_std = (pga_std[k, :, 0] * pga_std[k, :, 1]).sum()
            mu_grid = (st_grid_pred[k, :, 0] * st_grid_pred[k, :, 1]).sum()
            p1_std = exceedance_prob(pga_std[k:k+1], thresholds_log[0])[0]
            p1_grid = exceedance_prob(st_grid_pred[k:k+1], thresholds_log[0])[0]
            print(f"  {name:10s} | mu={mu_std:+.3f} P(>1%g)={p1_std:.3f}"
                  f" | mu={mu_grid:+.3f} P(>1%g)={p1_grid:.3f}"
                  f" | dmu={mu_grid-mu_std:+.4f}")
        print("=== END VALIDATION ===\n")
        print(f"validation log written to {val_path}")
        _tee.close()
        return

    # ---- build rows (one inference per event) --------------------------
    base_rows = [_build_row(evid) for evid in event_ids]

    if len(event_ids) == 1:
        ids_part = event_ids[0]
    else:
        ids_part = "_".join(event_ids)
    grid_tag = f"_g{args.grid}" if args.grid != 120 else ""

    out_root = os.path.join(args.output_dir, "scenarios")
    os.makedirs(out_root, exist_ok=True)

    msize = args.median_size
    med_tag = f"_med{msize}" if msize and msize > 1 else ""

    for scheme in schemes:
        alphas = alpha_table[scheme]
        for psig in prob_sigmas:
            rows = [_attach_grid_thr(r, alphas, msize, args.grid,
                                     prob_sigma=psig)
                    for r in base_rows]
            if args.fig_name:
                sig_tag = f"_sig{psig:g}" if psig else ""
                sc_tag = f"_{scheme}" if scheme != "validation" else ""
                stem = f"{args.fig_name}{sc_tag}{sig_tag}"
            else:
                sig_tag = f"_sig{psig:g}" if psig else ""
                mode_tag = (f"_{args.target_mode}"
                            if args.target_mode != "packed" else "")
                style_tag = "_te" if args.team_exact else ""
                stem = (f"fig_scenario_{ids_part}_{scheme}"
                        f"{sig_tag}{med_tag}{mode_tag}{grid_tag}{style_tag}")
            print(f"writing {stem}.{{pdf,png}}  "
                  f"(banded, alphas={alphas}, sigma={psig}, "
                  f"median={msize}, grid={args.grid})")
            if args.team_exact:
                plot_scenario_team(
                    rows, out_root, cutouts,
                    thresholds_pctg=[1, 2, 5, 10, 20],
                    title=args.title, stem=stem,
                )
            else:
                plot_scenario(
                    rows, out_root, cutouts,
                    thresholds_pctg=[1, 2, 5, 10, 20],
                    title=args.title, stem=stem,
                )

    for c_alpha in cont_alphas:
        for psig in prob_sigmas:
            rows = [_attach_grid_thr(r, alphas=None, median_size=msize,
                                     grid_resolution=args.grid,
                                     prob_sigma=psig,
                                     continuous_alpha=c_alpha)
                    for r in base_rows]
            if args.fig_name:
                sig_tag = f"_sig{psig:g}" if psig else ""
                stem = f"{args.fig_name}_cont{c_alpha:g}{sig_tag}"
            else:
                sig_tag = f"_sig{psig:g}" if psig else ""
                mode_tag = (f"_{args.target_mode}"
                            if args.target_mode != "packed" else "")
                stem = (f"fig_scenario_{ids_part}_cont{c_alpha:g}"
                        f"{sig_tag}{med_tag}{mode_tag}{grid_tag}")
            print(f"writing {stem}.{{pdf,png}}  "
                  f"(continuous, alpha={c_alpha}, sigma={psig}, "
                  f"median={msize}, grid={args.grid})")
            plot_scenario(
                rows, out_root, cutouts,
                thresholds_pctg=[1, 2, 5, 10, 20],
                title=args.title + f" — continuous α={c_alpha}",
                stem=stem,
            )


if __name__ == "__main__":
    main()
