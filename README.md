# TEAM_pytorch

A PyTorch reimplementation of the **Transformer Earthquake Alerting Model
(TEAM)**, a deep-learning method for earthquake early warning that predicts peak
ground acceleration (PGA) probabilistically at arbitrary target coordinates.
TEAM was introduced by Münchmeyer et al. (2021) in TensorFlow/Keras.

The model takes the waveforms recorded so far by a seismic network and outputs,
for every target location, a five-component Gaussian mixture over log₁₀(PGA).
Exceedance probabilities for any threshold follow from that mixture, and a
warning is issued the first time the probability crosses a decision level α.

![TEAM architecture](experiments/chile_pga/evaluation/test/metrics/paper/fig_architecture.png)

Each station's waveform is encoded by a shared convolutional network and combined
with its position embedding; target locations enter through their position
embedding only. Six transformer layers combine the stations, and a mixture
density network returns a five-component Gaussian mixture over log₁₀(PGA) for
each target. Adapted from Münchmeyer et al. (2021).

This repository also contains the training and evaluation pipeline used for a
study of earthquake early warning on the Chilean subduction margin.

![Warning surfaces for the M8.2 Iquique sequence](experiments/chile_pga/evaluation/test/metrics/paper/scenarios/fig_iquique_sequence.png)

Highest PGA threshold warned across the region at 4, 8, 16 and 25 s after
the first P-arrival, for the 2014 M8.2 Iquique mainshock and two aftershocks.
Triangles are stations, coloured by the PGA they went on to record; the star is
the epicentre. All figures below come from the example run in
`experiments/chile_pga`, which is included in this repository.

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 or newer. The pinned `torch==2.5.1` is the CPU/generic build; for
GPU support install the wheel matching your CUDA version from
<https://pytorch.org>. `numpy` must stay below 2.0.

There is no package to install. The scripts run from the repository root and
add `src/` to the import path themselves.

## Data

Datasets are **not** included. The Chilean strong-motion dataset used in the
accompanying study is available separately, and its record documents the HDF5
layout the loader expects:

> Puente Huerta, J., Sippl, C. and Münchmeyer, J. (2026). A
> machine-learning-ready strong-motion dataset for earthquake early warning in
> Chile (2007-2020) \[Data set]. Zenodo.
> <https://doi.org/10.5281/zenodo.22072434>

Place it at `data/chile.hdf5`, or edit `data_path` in the config.

## Quickstart

The whole sequence runs in one command:

```bash
bash run_pipeline.sh
```

It runs eleven stages in order (train, evaluate on the test set, patch in late
threshold crossings, evaluate on the validation set, choose the decision levels
on the validation set, recover the dense mixture parameters, then compute the
metrics and build the figures) and stops at the first failure. Each stage is one
clearly marked block, so **comment out the ones you do not need**: stages 2-11
need stage 1's checkpoint but not stage 1 itself, so commenting out stage 1
alone rebuilds everything from a trained model. Paths and dataset settings are
variables at the top.

A GPU makes training, evaluation and the scenario maps much faster, but none of
them require one.

The same steps individually:

```bash
# 1. Train: single-station pretraining, then the full network.
python train.py --config configs/chile_pga.json --use_flexible_models

# 2. Evaluate on the test split -> predictions.pkl
python evaluate_strict.py \
    --experiment_path experiments/chile_pga \
    --pga --test --head_times --use_flexible_models \
    --alpha 0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95

# 3. Evaluate on the validation set -> evaluation/dev/predictions.pkl
python evaluate_strict.py \
    --experiment_path experiments/chile_pga \
    --pga --head_times --use_flexible_models \
    --alpha 0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95

# 4. Choose the decision levels on the validation set and score them on the
#    test set -> evaluation/alpha_validation/alpha_validation.csv
python alpha_validation.py --run experiments/chile_pga

# 5. Metrics at those decision levels: precision/recall, lead times, summary
#    tables. Add --paper_figures to also draw the paper figures.
python evaluation_metrics.py \
    --predictions_path experiments/chile_pga/evaluation/test/predictions.pkl \
    --data_path data/chile.hdf5 --mag_key magnitude --split test_2014 \
    --blacklist configs/blacklist_chile.txt \
    --alphas_from experiments/chile_pga/evaluation/alpha_validation/alpha_validation.csv
```

`--alpha` sets the decision levels stored in `predictions.pkl`, and step 4
chooses among those values, so changing the list changes what it can select.
For each threshold and scoring convention it takes the level that maximizes F1
on the validation set at 1, 2 and 5%g and reuses the 5%g level at 10 and 20%g,
where the validation set has too few exceedances; the test set is used only for
scoring. Without `--alphas_from`, step 5 reports the F1-optimal level on the
test set instead. `--head_times` records when each PGA threshold is first
crossed, which the lead-time analysis needs.


Training is not required to reproduce the evaluation: place a checkpoint
directory at `experiments/chile_pga` (with `event-*.pth` and the `config.json`
written during training) and run steps 2-5. `evaluate_strict.py` reads
`data_path` and `station_blacklist` from that `config.json`, so those must
resolve from the repository root.

## Paper figures

`run_pipeline.sh` writes the paper and supplement figures into
`experiments/chile_pga/evaluation/test/metrics/paper/`, and the comparison of
validation-selected and test-optimal decision levels into
`experiments/chile_pga/evaluation/alpha_validation/`. Two of them:

![Precision and recall against decision level](experiments/chile_pga/evaluation/test/metrics/paper/fig4_alt_pr_separated_fulltrace.png)

Precision and recall at each PGA threshold as the decision level α is swept,
with the operating point at the validation-selected α marked.

![Per-station warning timeline](experiments/chile_pga/evaluation/test/metrics/paper/fig68_warning_timeline_topmag.png)

Warning timeline per station for the two largest test events, at the 1, 2 and
5 %g thresholds. Each row is a station labelled with its distance, marking the
true threshold crossing and the warning issued ahead of it, with the resulting
recall per event.

## Repository layout

```
run_pipeline.sh           the eleven stages end to end, no scheduler needed
train.py                  single-station pretraining, then the full model
evaluate_strict.py        evaluation -> predictions.pkl
alpha_validation.py       decision levels chosen on the validation set
evaluation_metrics.py     precision/recall, lead times, summary tables
paper_figures.py          publication figure builders and plotting style
patch_predictions_fullcrossings.py
                          threshold crossings after the 30 s window closes
dense_preds_waveform_fig.py
                          mixture parameters on a dense 0.2 s grid
diag_prediction_updates.py
                          how the prediction is revised as each station reports
paper_scenario_iquique.py warning surfaces on a map grid
paper_training_curves.py  loss and learning rate across both training phases
paper_split_distributions.py
                          distributions of the training, validation and test sets
paper_reliability.py      reliability of the exceedance probabilities
src/models.py             model components and all loss functions
src/models_flexible.py    configuration-driven model assembly
src/model_components.py   reusable configurable blocks
src/utils/util.py         data generators and the sampling pipeline
src/data_loading/loader.py
                          HDF5 loading and train/validation/test splitting
```

`configs/chile_pga.json` reproduces the published Chile configuration: a 2014
leave-year-out split, in which all 2014 events form the test set, with the 2015
Illapel earthquake (event 900001) assigned to training through
`force_train_events`.
`configs/blacklist_chile.txt` excludes one station whose largest records are
instrument transients.

Checkpoints are plain `state_dict`s. Module attribute names and nesting order,
the `event*.pth` layout, the six-tuple layout of `predictions.pkl` and the
configuration key names are therefore fixed interfaces, and renaming them breaks
existing checkpoints.

## Citing

Please cite the original model and software:

> Münchmeyer, J., Bindi, D., Leser, U. and Tilmann, F. (2021). The transformer
> earthquake alerting model: a new versatile approach to earthquake early
> warning. *Geophysical Journal International*, 225(1), 646-656.
> <https://doi.org/10.1093/gji/ggaa609>

> Münchmeyer, J., Bindi, D., Leser, U. and Tilmann, F. (2021). TEAM - The
> transformer earthquake alerting model. GFZ Data Services.
> <https://doi.org/10.5880/GFZ.2.4.2021.003>

If you use this code:

> Puente Huerta, J., Sippl, C. and Münchmeyer, J. (2026). TEAM_pytorch: a
> PyTorch reimplementation of the Transformer Earthquake Alerting Model
> \[Software]. Zenodo. <https://doi.org/10.5281/zenodo.22143669>

If you use the Chile results:

> Puente Huerta, J., Sippl, C. and Münchmeyer, J. Transformer-Based Earthquake
> Early Warning for Chile: Evaluating Probabilistic Deep Learning for PGA
> Prediction. *(in review)*

If you use the dataset:

> Puente Huerta, J., Sippl, C. and Münchmeyer, J. (2026). A
> machine-learning-ready strong-motion dataset for earthquake early warning in
> Chile (2007-2020) \[Data set]. Zenodo.
> <https://doi.org/10.5281/zenodo.22072434>

## License

GPL-3.0-or-later, as a work derived from TEAM (Copyright 2021 Helmholtz Centre
Potsdam GFZ). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). This is an
independent reimplementation, not produced or endorsed by the GFZ Helmholtz
Centre for Geosciences.
