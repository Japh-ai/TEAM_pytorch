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
Flexible, configuration-driven transformer models

Usage:
```python
from models_flexible import build_flexible_transformer_model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from model_components import (
    FlexibleNormalizedScaleEmbedding,
    FlexibleMLP,
    DimensionCalculator,
)

from models import (
    MixtureOutput,
    Transformer,
    PositionEmbedding,
    LayerNormalization,
    AddEventToken,
    GlobalMaxPooling1DMasked,
    mixture_density_loss,
    time_distributed_loss,
)


class FlexibleSingleStationModel(nn.Module):
    """
    Single station model with flexible waveform embedding

    Config example:
    ```json
    {
        "waveform_embedding": {...},
        "magnitude_mlp": {
            "dims": [150, 100, 50, 30, 10],
            "activation": "relu"
        },
        "magnitude_mixture": 5,
        "bias_mag_mu": 1.8,
        "bias_mag_sigma": 0.2
    }
    ```
    """

    def __init__(self, config, input_shape, waveform_model=None):
        """
        Initialize single station model
        """
        super().__init__()

        if waveform_model is None:
            waveform_config = config.get(
                "waveform_embedding", self._get_default_waveform_config()
            )
            self.waveform_model = FlexibleNormalizedScaleEmbedding(
                waveform_config, input_shape
            )
        else:
            self.waveform_model = waveform_model

        emb_dim = self.waveform_model.output_dim

        mag_mlp_config = config.get(
            "magnitude_mlp", {"dims": [150, 100, 50, 30, 10], "activation": "relu"}
        )
        self.mlp_mag_single_station = FlexibleMLP(emb_dim, mag_mlp_config)

        magnitude_mixture = config.get("magnitude_mixture", 5)
        bias_mag_mu = config.get("bias_mag_mu", 1.8)
        bias_mag_sigma = config.get("bias_mag_sigma", 0.2)
        activation = config.get("activation", "relu")
        sigma_softplus = config.get("sigma_softplus", False)

        self.output_model_single_station = MixtureOutput(
            input_dim=self.mlp_mag_single_station.output_dim,
            n=magnitude_mixture,
            d=1,
            activation=activation,
            bias_mu=bias_mag_mu,
            bias_sigma=bias_mag_sigma,
            sigma_softplus=sigma_softplus,
        )

    @staticmethod
    def _get_default_waveform_config():
        """Default waveform configuration"""
        return {
            "type": "normalized_scale",
            "normalization": "max_abs",
            "include_scale_feature": True,
            "eps": 1e-8,
            "conv2d_layers": [
                {
                    "filters": 8,
                    "kernel": [5, 1],
                    "stride": [5, 1],
                    "activation": "relu",
                },
                {
                    "filters": 32,
                    "kernel": [16, 3],
                    "stride": [1, 3],
                    "activation": "relu",
                },
            ],
            "conv1d_layers": [
                {"filters": 64, "kernel": 16, "activation": "relu", "maxpool": 2},
                {"filters": 128, "kernel": 16, "activation": "relu", "maxpool": 2},
                {"filters": 32, "kernel": 8, "activation": "relu", "maxpool": 2},
                {"filters": 32, "kernel": 8, "activation": "relu"},
                {"filters": 16, "kernel": 4, "activation": "relu"},
            ],
            "mlp": {"dims": [500, 500, 500], "activation": "relu"},
        }

    def forward(self, x):
        emb = self.waveform_model(x)
        emb = self.mlp_mag_single_station(emb)
        out = self.output_model_single_station(emb)
        return out


class FlexibleFullModel(nn.Module):
    """
    Full transformer model with flexible waveform embedding
    """

    def __init__(self, config, input_shape, waveform_model=None):
        """
        Initialize full model
        """
        super().__init__()

        self.max_stations = config.get("max_stations", 25)
        self.n_pga_targets = config.get("n_pga_targets", 0)
        self.no_event_token = config.get("no_event_token", False)
        self.skip_transformer = config.get("skip_transformer", False)
        self.borehole = config.get("borehole", False)
        self.alternative_coords_embedding = config.get(
            "alternative_coords_embedding", False
        )

        if waveform_model is None:
            waveform_config = config.get(
                "waveform_embedding",
                FlexibleSingleStationModel._get_default_waveform_config(),
            )
            self.waveform_model = FlexibleNormalizedScaleEmbedding(
                waveform_config, input_shape
            )
        else:
            self.waveform_model = waveform_model

        emb_dim = self.waveform_model.output_dim

        self.emb_layer_norm = LayerNormalization()

        if not self.alternative_coords_embedding:
            wavelength = config.get("wavelength", [[0.01, 10], [0.01, 10], [0.01, 10]])
            rotation = config.get("rotation", None)
            rotation_anchor = config.get("rotation_anchor", None)
            rotation_per_wavelength = config.get("rotation_per_wavelength", False)

            self.coords_emb = PositionEmbedding(
                wavelengths=wavelength,
                emb_dim=emb_dim,
                borehole=self.borehole,
                rotation=rotation,
                rotation_anchor=rotation_anchor,
                rotation_per_wavelength=rotation_per_wavelength,
            )

            if self.n_pga_targets > 0:
                self.pga_emb = PositionEmbedding(
                    wavelengths=wavelength,
                    emb_dim=emb_dim,
                    borehole=self.borehole,
                    rotation=rotation,
                    rotation_anchor=rotation_anchor,
                    rotation_per_wavelength=rotation_per_wavelength,
                )
            else:
                self.pga_emb = None
            self.proj_alt = None
        else:
            self.coords_emb = None
            self.pga_emb = None
            if not self.skip_transformer:
                meta_dim = 4 if self.borehole else 3
                self.proj_alt = nn.Linear(emb_dim + meta_dim, emb_dim)
            else:
                self.proj_alt = None

        if not self.skip_transformer:
            transformer_layers = config.get("transformer_layers", 6)
            hidden_dropout = config.get("hidden_dropout", 0.0)
            mad_params = config.get(
                "mad_params",
                {"n_heads": 10, "att_dropout": 0.0, "initializer_range": 0.02},
            )
            ffn_params = config.get("ffn_params", {"hidden_dim": 1000})

            att_masking = True if self.n_pga_targets > 0 else False

            mad_params_clean = mad_params.copy()
            mad_params_clean.pop("att_masking", None)

            if "initializer_range" in mad_params_clean:
                r = mad_params_clean.pop("initializer_range")
                mad_params_clean["kernel_initializer"] = {"minval": -r, "maxval": r}

            transformer_max_stations = (
                self.max_stations
                + (0 if self.no_event_token else 1)
                + self.n_pga_targets
            )

            self.transformer = Transformer(
                max_stations=transformer_max_stations,
                emb_dim=emb_dim,
                att_masking=att_masking,
                layers=transformer_layers,
                hidden_dropout=hidden_dropout,
                mad_params=mad_params_clean,
                ffn_params=ffn_params,
            )
            self.skip_transformer_mlp = None
            self.global_max_pool = None
        else:
            mlp_input_length = emb_dim
            if self.alternative_coords_embedding:
                mlp_input_length += 3

            self.skip_transformer_mlp = FlexibleMLP(
                mlp_input_length,
                {
                    "dims": [emb_dim, emb_dim],
                    "activation": config.get("activation", "relu"),
                },
            )
            self.global_max_pool = GlobalMaxPooling1DMasked()
            self.transformer = None

        if not (self.skip_transformer or self.no_event_token):
            event_token_init_range = config.get("event_token_init_range", None)
            self.add_event_token = AddEventToken(
                fixed=False, init_range=event_token_init_range
            )
        else:
            self.add_event_token = None

        output_mlp_dims = config.get("output_mlp_dims", [150, 100, 50, 30, 10])
        output_location_dims = config.get(
            "output_location_dims", [150, 100, 50, 50, 50]
        )
        activation = config.get("activation", "relu")

        magnitude_mixture = config.get("magnitude_mixture", 5)
        bias_mag_mu = config.get("bias_mag_mu", 1.8)
        bias_mag_sigma = config.get("bias_mag_sigma", 0.2)
        sigma_softplus = config.get("sigma_softplus", False)

        self.mlp_mag = FlexibleMLP(
            emb_dim, {"dims": output_mlp_dims, "activation": activation}
        )
        self.output_model = MixtureOutput(
            input_dim=self.mlp_mag.output_dim,
            n=magnitude_mixture,
            bias_mu=bias_mag_mu,
            bias_sigma=bias_mag_sigma,
            sigma_softplus=sigma_softplus,
        )

        location_mixture = config.get("location_mixture", 5)
        bias_loc_mu = config.get("bias_loc_mu", 0)
        bias_loc_sigma = config.get("bias_loc_sigma", 1)

        self.mlp_loc = FlexibleMLP(
            emb_dim, {"dims": output_location_dims, "activation": activation}
        )
        self.output_model_loc = MixtureOutput(
            input_dim=self.mlp_loc.output_dim,
            n=location_mixture,
            d=3,
            bias_mu=bias_loc_mu,
            bias_sigma=bias_loc_sigma,
            activation="linear",
            sigma_softplus=sigma_softplus,
        )

        if self.n_pga_targets > 0:
            pga_mixture = config.get("pga_mixture", 5)
            bias_pga_mu = config.get("bias_pga_mu", -5)
            bias_pga_sigma = config.get("bias_pga_sigma", 1)
            self.mlp_pga = FlexibleMLP(
                emb_dim, {"dims": output_mlp_dims, "activation": activation}
            )
            self.output_model_pga = MixtureOutput(
                input_dim=self.mlp_pga.output_dim,
                n=pga_mixture,
                activation="linear",
                bias_mu=bias_pga_mu,
                bias_sigma=bias_pga_sigma,
                sigma_softplus=sigma_softplus,
            )
        else:
            self.mlp_pga = None
            self.output_model_pga = None

        self.dataset_bias = config.get("dataset_bias", False)
        if self.dataset_bias:
            n_datasets = config.get("n_datasets", 2)
            self.dataset_embedding = nn.Embedding(n_datasets, 1)
            nn.init.zeros_(self.dataset_embedding.weight)

    def forward(self, inputs):
        """
        Forward pass - same interface as original models.py
        inputs: [waveforms, metadata] + optional [pga_targets]
        """
        waveforms = inputs[0]  # (batch, max_stations, trace_length, channels)
        metadata = inputs[1]  # (batch, max_stations, coord_dims)

        att_mask = None
        batch_size = waveforms.shape[0]
        emb_dim = self.waveform_model.output_dim

        waveforms_mask = (waveforms != 0).any(dim=(2, 3))
        coords_mask = (metadata != 0).any(dim=2)
        station_mask = waveforms_mask & coords_mask

        waveforms_flat = waveforms.view(-1, *waveforms.shape[2:])
        waveforms_emb_flat = self.waveform_model(waveforms_flat)
        waveforms_emb = waveforms_emb_flat.view(batch_size, self.max_stations, emb_dim)

        waveforms_emb = self.emb_layer_norm(waveforms_emb, mask=station_mask)

        if not self.alternative_coords_embedding:
            coords_emb = self.coords_emb(metadata, mask=station_mask)
            emb = waveforms_emb + coords_emb
        else:
            concat = torch.cat([waveforms_emb, metadata], dim=-1)
            if self.proj_alt is not None:
                emb = self.proj_alt(concat)
            else:
                emb = concat

        if self.add_event_token is not None:
            emb = self.add_event_token(emb)
            event_mask = torch.ones(
                batch_size, 1, dtype=torch.bool, device=waveforms.device
            )
            mask = torch.cat([event_mask, station_mask], dim=1)
        else:
            mask = station_mask

        if self.n_pga_targets > 0 and len(inputs) >= 3:
            pga_targets = inputs[2]
            emb_positions = emb.shape[1]

            att_mask_stations = torch.ones(
                batch_size, emb_positions, device=emb.device, dtype=torch.bool
            )
            att_mask_pga = torch.zeros(
                batch_size, self.n_pga_targets, device=emb.device, dtype=torch.bool
            )
            att_mask = torch.cat([att_mask_stations, att_mask_pga], dim=1)

            pga_targets_mask = (pga_targets != 0).any(dim=2)
            pga_emb_out = self.pga_emb(pga_targets, mask=pga_targets_mask)

            emb = torch.cat([emb, pga_emb_out], dim=1)
            mask = torch.cat([mask, pga_targets_mask], dim=1)

        if not self.skip_transformer:
            if self.n_pga_targets > 0 and len(inputs) >= 3:
                emb = self.transformer(emb, att_mask=att_mask, mask=mask)
            else:
                emb = self.transformer(emb, mask=mask)
        else:
            emb_flat = emb.view(-1, emb.shape[-1])
            emb_mlp_flat = self.skip_transformer_mlp(emb_flat)
            emb = emb_mlp_flat.view(emb.shape[0], emb.shape[1], -1)
            emb = self.global_max_pool(emb, mask=mask)

        outputs = []

        dataset_id = inputs[3] if (self.dataset_bias and len(inputs) > 3) else None

        if not self.no_event_token:
            if self.skip_transformer:
                event_emb = emb
            else:
                event_emb = emb[:, 0, :]

            mag_embedding = self.mlp_mag(event_emb)
            out = self.output_model(mag_embedding)

            if self.dataset_bias and dataset_id is not None:
                bias = self.dataset_embedding(dataset_id.long().squeeze(-1))  # (batch, 1)
                out = torch.cat([
                    out[:, :, 0:1],                         # alpha: unchanged
                    out[:, :, 1:2] + bias.unsqueeze(1),     # mu: add per-dataset bias
                    out[:, :, 2:3],                         # sigma: unchanged
                ], dim=-1)

            outputs.append(out)

            loc_embedding = self.mlp_loc(event_emb)
            out_loc = self.output_model_loc(loc_embedding)
            outputs.append(out_loc)

        if self.n_pga_targets > 0:
            pga_emb_extracted = emb[:, -self.n_pga_targets :, :]
            pga_emb_flat = pga_emb_extracted.contiguous().view(-1, emb_dim)
            pga_processed_flat = self.mlp_pga(pga_emb_flat)
            pga_processed = pga_processed_flat.view(batch_size, self.n_pga_targets, -1)

            output_pga_flat = self.output_model_pga(pga_processed_flat)
            M = self.output_model_pga.n
            output_pga = output_pga_flat.view(batch_size, self.n_pga_targets, M, 3)
            outputs.append(output_pga)

        return outputs


def build_flexible_transformer_model(config, trace_length=3000, **kwargs):
    """
    Build flexible transformer model from config - TEAM-style with weight sharing

    Example config:
    ```json
    {
        "max_stations": 25,
        "borehole": false,
        "waveform_embedding": {
            "type": "normalized_scale",
            "conv2d_layers": [...],
            "conv1d_layers": [...],
            "mlp": {...}
        },
        "transformer_layers": 6,
        "magnitude_mixture": 5,
        ...
    }
    ```
    """

    if kwargs:
        print(
            f'[Flexible Models] Warning: Unused parameters: {", ".join(kwargs.keys())}'
        )

    if config.get("borehole", False):
        input_shape = (trace_length, 6)
    else:
        input_shape = (trace_length, 3)

    if "waveform_embedding" in config:
        waveform_config = config["waveform_embedding"]
        is_valid, message, final_dim = DimensionCalculator.validate_architecture(
            waveform_config, input_shape
        )
        print(f"[Flexible Models] Architecture validation: {message}")
        if not is_valid:
            raise ValueError(f"Invalid architecture configuration: {message}")

    # ============================================================================
    print(f"[Flexible Models] Building flexible models with input shape: {input_shape}")
    print(f"[Flexible Models] Creating SHARED waveform model (TEAM-style)...")

    waveform_config = config.get(
        "waveform_embedding",
        FlexibleSingleStationModel._get_default_waveform_config(),
    )
    shared_waveform_model = FlexibleNormalizedScaleEmbedding(
        waveform_config, input_shape
    )

    waveform_params = sum(p.numel() for p in shared_waveform_model.parameters())
    print(f"[Flexible Models] Shared waveform model parameters: {waveform_params:,}")

    single_station_model = FlexibleSingleStationModel(
        config, input_shape, waveform_model=shared_waveform_model
    )
    full_model = FlexibleFullModel(
        config, input_shape, waveform_model=shared_waveform_model
    )

    assert (
        single_station_model.waveform_model is full_model.waveform_model
    ), " Models are not sharing waveform_model instance!"

    print("[Flexible Models] Weight sharing verified: single_station and full_model share waveform_model")
    print(
        f"[Flexible Models] Single station model parameters: {sum(p.numel() for p in single_station_model.parameters()):,}"
    )
    print(
        f"[Flexible Models] Full model parameters: {sum(p.numel() for p in full_model.parameters()):,}"
    )

    return single_station_model, full_model


__all__ = [
    "build_flexible_transformer_model",
    "FlexibleSingleStationModel",
    "FlexibleFullModel",
    "mixture_density_loss",
    "time_distributed_loss",
]
