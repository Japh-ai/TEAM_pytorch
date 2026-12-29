#!/usr/bin/env bash
# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
# The full pipeline that produced the published Chile results: train, evaluate,
# then build the paper figures.
#
#     bash run_pipeline.sh
#
# Comment out the stages you do not want. Stages 2-11 need stage 1's checkpoint
# but not stage 1 itself, so the figures can be rebuilt without retraining by
# commenting out stage 1 alone.
#
# A GPU makes stages 1, 2, 4, 6 and 9 much faster but none of them require one. On
# CPU, training is impractical.
#
# The settings below reproduce the published run. For another dataset change
# CONFIG, DATA, SPLIT and MAG_KEY; the event IDs in stages 7-9 are Chile events
# and would need changing too.

set -e                       # stop at the first failing stage
cd "$(dirname "$0")"

PY=python
CONFIG=configs/chile_pga.json
RUN=experiments/chile_pga    # weight_path as set inside the config
DATA=data/chile.hdf5
BLACKLIST=configs/blacklist_chile.txt
SPLIT=test_2014
MAG_KEY=magnitude

EVAL="$RUN/evaluation/test"
OUT="$EVAL/metrics/paper"
ALPHA_CSV="$RUN/evaluation/alpha_validation/alpha_validation.csv"

# Decision levels stored in predictions.pkl. Stage 5 chooses among exactly
# these, so changing them changes what it can select.
ALPHAS=0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95


# --- 1. Train ---------------------------------------------------------------
# Single-station pretraining, then the full network. Writes checkpoints,
# losses.txt, hist.pkl and the tensorboard logs into $RUN.
$PY train.py \
    --config "$CONFIG" \
    --use_flexible_models


# --- 2. Evaluate on the test set --------------------------------------------
# Writes predictions.pkl and evaluate.txt into $EVAL.
$PY evaluate_strict.py \
    --experiment_path "$RUN" \
    --pga --test --head_times --use_flexible_models \
    --alpha "$ALPHAS"


# --- 3. Late threshold crossings --------------------------------------------
# Stage 2 records only crossings inside the 30 s window; this adds the ones
# after it closes, which at 1%g is the difference between 231 and 301
# exceedances. Needs a dataset carrying a 'pga_times_full' array -- comment
# this stage out for datasets without one, and use predictions.pkl below.
$PY patch_predictions_fullcrossings.py \
    --predictions_path "$EVAL/predictions.pkl" \
    --orig_hdf5 "$DATA" --new_hdf5 "$DATA" \
    --blacklist "$BLACKLIST" --split "$SPLIT" \
    --out "$EVAL/predictions_fullcrossings.pkl"

PREDS="$EVAL/predictions_fullcrossings.pkl"   # -> "$EVAL/predictions.pkl" if stage 3 is skipped


# --- 4. Evaluate on the validation set --------------------------------------
$PY evaluate_strict.py \
    --experiment_path "$RUN" \
    --pga --head_times --use_flexible_models \
    --alpha "$ALPHAS"


# --- 5. Decision levels ----------------------------------------------------
$PY alpha_validation.py \
    --run "$RUN" --data_path "$DATA" --blacklist "$BLACKLIST" \
    --split "$SPLIT" --mag_key "$MAG_KEY"

ALPHA_1PCT=$($PY -c "import pandas as pd, sys; d = pd.read_csv(sys.argv[1]); \
print(d[(d.rule == 'per_threshold') & (d.convention == 'lead_time') & (d.threshold == '1%g')].alpha.iloc[0])" "$ALPHA_CSV")


# --- 6. Dense MDN parameters ------------------------------------------------
# Mixture parameters on a 0.2 s grid, so the waveform figure's warning times
# agree with the other figures.
$PY dense_preds_waveform_fig.py \
    --experiment_path "$RUN" \
    --output "$EVAL/dense_preds_waveform.pkl" \
    --verify "$PREDS" \
    --use_flexible_models --n_events 2 --mag_key "$MAG_KEY"


# --- 7. Metrics and figures ------------------------------------------------
# results_summary.txt, results_all_alphas.csv, results_best.csv, plus the
# precision-recall, lead-time, warning-timeline, per-event PDF grid and
# waveform figures.
$PY evaluation_metrics.py \
    --predictions_path "$PREDS" \
    --data_path "$DATA" \
    --mag_key "$MAG_KEY" --split "$SPLIT" \
    --blacklist "$BLACKLIST" \
    --alphas_from "$ALPHA_CSV" \
    --paper_figures --paper_event_id 75757 \
    --dense_preds "$EVAL/dense_preds_waveform.pkl"


# --- 8. Prediction updates (2 figures) --------------------------------------
$PY diag_prediction_updates.py \
    --dense "$EVAL/dense_preds_waveform.pkl" --event 75757 \
    --data_path "$DATA" --blacklist "$BLACKLIST" \
    --alpha "$ALPHA_1PCT" \
    --output "$OUT/fig_prediction_updates"

$PY diag_prediction_updates.py \
    --dense "$EVAL/dense_preds_waveform.pkl" --event 75758 \
    --stations CX.PB01,CX.PB02,CX.PB07,CX.PB03 \
    --data_path "$DATA" --blacklist "$BLACKLIST" \
    --alpha "$ALPHA_1PCT" \
    --output "$OUT/fig_prediction_updates_M7.5"


# --- 9. Scenario maps (1 figure) --------------------------------------------
# Needs cartopy.
$PY paper_scenario_iquique.py \
    --config "$CONFIG" \
    --checkpoint_dir "$RUN" \
    --data_path "$DATA" \
    --output_dir "$OUT" \
    --event_ids 75757,75758,75947 \
    --alpha_schemes validation --prob_sigmas 0 --continuous_alphas "" \
    --team_exact --grid 240 \
    --title "M8.2 Iquique mainshock and aftershocks" \
    --fig_name fig_iquique_sequence


# --- 10. Training curves (1 figure) -----------------------------------------
# Reading the tensorboard logs takes a couple of minutes, so the scalars are
# cached to an .npz on the first run and reused afterwards.
if [ -f "$RUN/training_scalars.npz" ]; then
    SRC=(--from_dump "$RUN/training_scalars.npz")
else
    SRC=(--tensorboard_logdir "$RUN/tensorboard" --dump_to "$RUN/training_scalars.npz")
fi
MPLBACKEND=Agg $PY paper_training_curves.py \
    "${SRC[@]}" \
    --output_dir "$OUT" \
    --warmup_epochs_full 3


# --- 11. Further figures (2 figures) ---------------------------------------
$PY paper_split_distributions.py --config "$CONFIG" --data_path "$DATA" --output_dir "$OUT"
$PY paper_reliability.py --run "$RUN" --data_path "$DATA" --blacklist "$BLACKLIST" \
    --split "$SPLIT" --out_dir "$OUT"


echo
echo "Figures written to $OUT and $RUN/evaluation/alpha_validation"
