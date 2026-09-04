# TEAM_pytorch - a PyTorch reimplementation of the Transformer Earthquake
# Alerting Model (TEAM).
#
# Copyright (C) 2026 Jorge Puente Huerta, Christian Sippl, Jannes Münchmeyer
#
# Derived from TEAM, Copyright (C) 2021 Helmholtz Centre Potsdam GFZ German
# Research Centre for Geosciences, licensed under the GNU General Public
# License version 3 (doi:10.5880/GFZ.2.4.2021.003).
#
# This file reimplements TEAM's models.py in PyTorch, following its structure
# closely so the two can be compared.
#
import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class MLP(nn.Sequential):
    """PyTorch reimplementation of TEAM's MLP class
    Multi-layer perceptron with configurable dimensions and activations"""

    def __init__(
        self, input_dim, dims=(100, 50), activation="relu", last_activation=None
    ):
        layers = []
        if last_activation is None:
            last_activation = activation

        act_fn = self._get_activation(activation)
        last_act_fn = self._get_activation(last_activation)

        first_linear = nn.Linear(input_dim, dims[0])
        nn.init.xavier_uniform_(first_linear.weight)
        nn.init.zeros_(first_linear.bias)
        layers.append(first_linear)
        layers.append(act_fn)
        for i in range(len(dims) - 1):
            linear = nn.Linear(dims[i], dims[i + 1])
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            if i < len(dims) - 2:
                layers.append(act_fn)
            else:
                layers.append(last_act_fn)
        super(MLP, self).__init__(*layers)

    def _get_activation(self, activation):
        """Get PyTorch activation function from string"""
        if activation == "relu":
            return nn.ReLU()
        elif activation == "sigmoid":
            return nn.Sigmoid()
        elif activation == "tanh":
            return nn.Tanh()
        elif activation == "softmax":
            return nn.Softmax(dim=-1)
        elif activation is None:
            return nn.Identity()
        else:
            raise ValueError(f"Unknown activation: {activation}")


class StripMask(nn.Module):
    """PyTorch reimplementation of TEAM's StripMask layer
    Removes masking from input tensors (no-op in PyTorch)"""

    def __init__(self):
        super(StripMask, self).__init__()

    def forward(self, x):
        # PyTorch does not need the mask stripping Keras requires
        return x


class MixtureOutput(nn.Module):
    """PyTorch reimplementation of TEAM's MixtureOutput class
    Creates mixture density network outputs (alpha, mu, sigma)"""

    def __init__(
        self,
        input_dim,
        n,
        d=1,
        activation="relu",
        eps=1e-4,
        bias_mu=1.8,
        bias_sigma=0.2,
        sigma_softplus=False,
    ):
        super(MixtureOutput, self).__init__()
        self.n = n
        self.d = d
        self.eps = eps
        self.sigma_softplus = sigma_softplus

        self.strip_mask = StripMask()

        self.alpha_layer = nn.Linear(input_dim, n)
        nn.init.xavier_uniform_(self.alpha_layer.weight)
        nn.init.zeros_(self.alpha_layer.bias)

        self.mu_layer = nn.Linear(input_dim, n * d)
        nn.init.xavier_uniform_(self.mu_layer.weight)
        nn.init.constant_(self.mu_layer.bias, bias_mu)

        # Sigma (standard deviations) - must be positive
        self.sigma_layer = nn.Linear(input_dim, n * d)
        nn.init.xavier_uniform_(self.sigma_layer.weight)
        nn.init.constant_(self.sigma_layer.bias, bias_sigma)

        self.activation = self._get_activation(activation)

    def _get_activation(self, activation):
        """Get PyTorch activation function from string"""
        if activation == "relu":
            return nn.ReLU()
        elif activation == "sigmoid":
            return nn.Sigmoid()
        elif activation == "tanh":
            return nn.Tanh()
        elif activation == "linear" or activation is None:
            return nn.Identity()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x):
        x = self.strip_mask(x)
        alpha = F.softmax(self.alpha_layer(x), dim=-1)

        alpha = alpha.view(-1, self.n, 1)

        mu = self.activation(self.mu_layer(x))
        mu = mu.view(-1, self.n, self.d)

        if self.sigma_softplus:
            sigma = F.softplus(self.sigma_layer(x)) + self.eps
        else:
            sigma = F.relu(self.sigma_layer(x)) + self.eps
        sigma = sigma.view(-1, self.n, self.d)

        out = torch.cat([alpha, mu, sigma], dim=2)

        return out


class NormalizedScaleEmbedding(nn.Module):
    """PyTorch reimplementation of TEAM's NormalizedScaleEmbedding class
    Follows TEAM's architecture and layer dimensions"""

    def __init__(
        self,
        input_shape,
        activation="relu",
        downsample=1,
        mlp_dims=(500, 300, 200, 150),
        eps=1e-8,
    ):
        super(NormalizedScaleEmbedding, self).__init__()
        self.activation = activation
        self.input_shape = input_shape  # (time_samples, channels) e.g., (3000, 3)
        self.downsample = downsample
        self.mlp_dims = mlp_dims
        self.eps = eps

        self.act_fn = self._get_activation(activation)

        self.conv2d_1 = nn.Conv2d(
            1, 8, kernel_size=(downsample, 1), stride=(downsample, 1)
        )
        nn.init.xavier_uniform_(self.conv2d_1.weight)
        nn.init.zeros_(self.conv2d_1.bias)

        self.conv2d_2 = nn.Conv2d(8, 32, kernel_size=(16, 3), stride=(1, 3))
        nn.init.xavier_uniform_(self.conv2d_2.weight)
        nn.init.zeros_(self.conv2d_2.bias)

        self.conv1d_input_channels = 32 * (input_shape[-1] // 3)  # 32 * (3 // 3) = 32

        self.conv1d_1 = nn.Conv1d(
            self.conv1d_input_channels, 64, kernel_size=16
        )
        nn.init.xavier_uniform_(self.conv1d_1.weight)
        nn.init.zeros_(self.conv1d_1.bias)
        self.maxpool1d_1 = nn.MaxPool1d(2)

        self.conv1d_2 = nn.Conv1d(64, 128, kernel_size=16)
        nn.init.xavier_uniform_(self.conv1d_2.weight)
        nn.init.zeros_(self.conv1d_2.bias)
        self.maxpool1d_2 = nn.MaxPool1d(2)

        self.conv1d_3 = nn.Conv1d(128, 32, kernel_size=8)
        nn.init.xavier_uniform_(self.conv1d_3.weight)
        nn.init.zeros_(self.conv1d_3.bias)
        self.maxpool1d_3 = nn.MaxPool1d(2)

        self.conv1d_4 = nn.Conv1d(32, 32, kernel_size=8)
        nn.init.xavier_uniform_(self.conv1d_4.weight)
        nn.init.zeros_(self.conv1d_4.bias)

        self.conv1d_5 = nn.Conv1d(32, 16, kernel_size=4)
        nn.init.xavier_uniform_(self.conv1d_5.weight)
        nn.init.zeros_(self.conv1d_5.bias)

        self.mlp = MLP(input_dim=865, dims=mlp_dims, activation=activation)

    def _get_activation(self, activation):
        """Get PyTorch activation function from string"""
        if activation == "relu":
            return nn.ReLU()
        elif activation == "sigmoid":
            return nn.Sigmoid()
        elif activation == "tanh":
            return nn.Tanh()
        elif activation is None:
            return nn.Identity()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x):
        """Follows TEAM's NormalizedScaleEmbedding forward pass"""
        batch_size = x.shape[0]

        max_abs = torch.max(torch.abs(x).view(batch_size, -1), dim=1, keepdim=True)[0]

        max_abs = max_abs.view(batch_size, 1, 1) + self.eps

        x_normalized = x / max_abs

        scale = (
            torch.log(torch.max(torch.abs(x).view(batch_size, -1), dim=1)[0] + self.eps)
            / 100.0
        )

        scale = scale.view(batch_size, 1)  # (batch_size, 1)

        x_normalized = x_normalized.unsqueeze(1)  # (batch, 1, time, channels)
        x_conv = self.act_fn(
            self.conv2d_1(x_normalized)
        )  # (batch, 8, time//downsample, channels)
        x_conv = self.act_fn(
            self.conv2d_2(x_conv)
        )  # (batch, 32, time_reduced, channels//3)
        batch, out_channels, height, width = x_conv.shape
        target_channels = (
            32 * self.input_shape[-1] // 3
        )  # Should be 32 for input_shape=(3000, 3)
        x_conv = x_conv.view(-1, target_channels)  # (batch * time_reduced, 32)

        time_steps = batch_size * height  # batch * time_reduced
        x_conv = x_conv.view(
            batch_size, height, target_channels
        )  # (batch, time_reduced, 32)
        x_conv = x_conv.transpose(1, 2)  # (batch, 32, time_reduced)

        x_conv = self.act_fn(self.conv1d_1(x_conv))
        x_conv = self.maxpool1d_1(x_conv)

        x_conv = self.act_fn(self.conv1d_2(x_conv))
        x_conv = self.maxpool1d_2(x_conv)

        x_conv = self.act_fn(self.conv1d_3(x_conv))
        x_conv = self.maxpool1d_3(x_conv)

        x_conv = self.act_fn(self.conv1d_4(x_conv))
        x_conv = self.act_fn(self.conv1d_5(x_conv))
        x_flat = x_conv.view(batch_size, -1)

        x_with_scale = torch.cat([x_flat, scale], dim=1)

        assert x_with_scale.shape[1] == 865, (
            f"NormalizedScaleEmbedding produced {x_with_scale.shape[1]} features, expected 865. "
            f"Check downsample parameter (should be 5 for input_shape=(3000,3))."
        )

        output = self.mlp(x_with_scale)

        return output


def build_transformer_model(
    max_stations,
    waveform_model_dims=(500, 500, 500),
    output_mlp_dims=(150, 100, 50, 30, 10),
    output_location_dims=(150, 100, 50, 50, 50),
    wavelength=((0.01, 10), (0.01, 10), (0.01, 10)),
    mad_params={"n_heads": 10, "att_dropout": 0.0, "initializer_range": 0.02},
    ffn_params={"hidden_dim": 1000},
    transformer_layers=6,
    hidden_dropout=0.0,
    activation="relu",
    n_pga_targets=0,
    location_mixture=5,
    pga_mixture=5,
    magnitude_mixture=5,
    borehole=False,
    bias_mag_mu=1.8,
    bias_mag_sigma=0.2,
    bias_loc_mu=0,
    bias_loc_sigma=1,
    event_token_init_range=None,
    dataset_bias=False,
    n_datasets=None,
    no_event_token=False,
    trace_length=3000,
    downsample=5,
    rotation=None,
    rotation_anchor=None,
    rotation_per_wavelength=False,
    skip_transformer=False,
    alternative_coords_embedding=False,
    **kwargs,
):
    """PyTorch reimplementation of TEAM's build_transformer_model function
    Returns both single_station_model and full_model"""
    if kwargs:
        print(f'Warning: Unused model parameters: {", ".join(kwargs.keys())}')

    emb_dim = waveform_model_dims[-1]
    mad_params = mad_params.copy()  # Avoid modifying the input dicts
    ffn_params = ffn_params.copy()

    if "initializer_range" in mad_params:
        r = mad_params["initializer_range"]
        mad_params["initializer_range"] = r

    if borehole:
        input_shape = (trace_length, 6)
        metadata_shape = (4,)
    else:
        input_shape = (trace_length, 3)
        metadata_shape = (3,)

    waveform_model = NormalizedScaleEmbedding(
        input_shape,
        downsample=downsample,
        activation=activation,
        mlp_dims=waveform_model_dims,
    )

    mlp_mag_single_station = MLP(
        input_dim=emb_dim, dims=output_mlp_dims, activation=activation
    )

    output_model_single_station = MixtureOutput(
        input_dim=output_mlp_dims[-1],
        n=magnitude_mixture,
        d=1,
        activation=activation,
        bias_mu=bias_mag_mu,
        bias_sigma=bias_mag_sigma,
    )

    class SingleStationModel(nn.Module):
        def __init__(self, waveform_model, mlp_mag, output_model):
            super().__init__()
            self.waveform_model = waveform_model
            self.mlp_mag_single_station = mlp_mag
            self.output_model_single_station = output_model

        def forward(self, x):
            emb = self.waveform_model(x)
            emb = self.mlp_mag_single_station(emb)
            out = self.output_model_single_station(emb)
            return out

    single_station_model = SingleStationModel(
        waveform_model, mlp_mag_single_station, output_model_single_station
    )

    if skip_transformer:
        transformer = None
    else:
        if n_pga_targets:
            att_masking = True
            mad_params = mad_params.copy()
            mad_params["att_masking"] = True
        else:
            att_masking = False
            mad_params = mad_params.copy()
            mad_params["att_masking"] = False

    mlp_mag = MLP(input_dim=emb_dim, dims=output_mlp_dims, activation=activation)
    output_model = MixtureOutput(
        input_dim=output_mlp_dims[-1],
        n=magnitude_mixture,
        bias_mu=bias_mag_mu,
        bias_sigma=bias_mag_sigma,
    )

    mlp_loc = MLP(input_dim=emb_dim, dims=output_location_dims, activation=activation)
    output_model_loc = MixtureOutput(
        input_dim=output_location_dims[-1],
        n=location_mixture,
        d=3,
        bias_mu=bias_loc_mu,
        bias_sigma=bias_loc_sigma,
        activation="linear",
    )

    if not skip_transformer:
        if not no_event_token:
            transformer_max_stations = max_stations + 1 + n_pga_targets
        else:
            transformer_max_stations = max_stations + n_pga_targets

        mad_params_fixed = mad_params.copy()
        if "initializer_range" in mad_params_fixed:
            r = mad_params_fixed.pop("initializer_range")
            mad_params_fixed["kernel_initializer"] = {"minval": -r, "maxval": r}

        transformer = Transformer(
            max_stations=transformer_max_stations,
            emb_dim=emb_dim,
            att_masking=att_masking,
            layers=transformer_layers,
            hidden_dropout=hidden_dropout,
            mad_params=mad_params_fixed,
            ffn_params=ffn_params,
        )

    mlp_pga = MLP(input_dim=emb_dim, dims=output_mlp_dims, activation=activation)
    output_model_pga = MixtureOutput(
        input_dim=output_mlp_dims[-1],
        n=pga_mixture,
        activation="linear",
        bias_mu=-5,
        bias_sigma=1,
    )

    class FullModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.waveform_model = waveform_model
            self.emb_layer_norm = LayerNormalization()

            if not alternative_coords_embedding:
                self.coords_emb = PositionEmbedding(
                    wavelengths=wavelength,
                    emb_dim=emb_dim,
                    borehole=borehole,
                    rotation=rotation,
                    rotation_anchor=rotation_anchor,
                    rotation_per_wavelength=rotation_per_wavelength,
                )  # Station coordinates and PGA target coordinates use separate embeddings
                if n_pga_targets > 0:
                    self.pga_emb = PositionEmbedding(
                        wavelengths=wavelength,
                        emb_dim=emb_dim,
                        borehole=borehole,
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
                # CRITICAL FIX: Project concatenated coords back to emb_dim for transformer
                if not skip_transformer:
                    meta_dim = 4 if borehole else 3
                    self.proj_alt = nn.Linear(emb_dim + meta_dim, emb_dim)
                else:
                    self.proj_alt = None

            self.transformer = transformer
            self.skip_transformer = skip_transformer

            if skip_transformer:
                mlp_input_length = emb_dim
                if alternative_coords_embedding:
                    mlp_input_length += 3  # metadata_shape[0] = 3 coordinates

                self.skip_transformer_mlp = MLP(
                    input_dim=mlp_input_length,
                    dims=[emb_dim, emb_dim],
                    activation=activation,
                )

                self.global_max_pool = GlobalMaxPooling1DMasked()
            else:
                self.skip_transformer_mlp = None
                self.global_max_pool = None
            self.mlp_mag = mlp_mag
            self.output_model = output_model
            self.mlp_loc = mlp_loc
            self.output_model_loc = output_model_loc
            self.mlp_pga = mlp_pga
            self.output_model_pga = output_model_pga

            if not (skip_transformer or no_event_token):
                self.add_event_token = AddEventToken(
                    fixed=False, init_range=event_token_init_range
                )
            else:
                self.add_event_token = None

        def forward(self, inputs):
            """
            Follows TEAM's input/output pattern:
            inputs: [waveform_inp, metadata_inp] + optional [pga_targets_inp, att_mask] + [dataset]
            outputs: [magnitude, location] + optional [pga]
            """
            waveforms = inputs[0]  # (batch, max_stations, trace_length, channels)
            metadata = inputs[1]  # (batch, max_stations, coord_dims)

            att_mask = None

            batch_size = waveforms.shape[0]

            waveforms_mask = (waveforms != 0).any(dim=(2, 3))
            coords_mask = (metadata != 0).any(dim=2)

            # CRITICAL FIX: Ensure station is valid only if BOTH waveforms AND coords are non-zero
            station_mask = waveforms_mask & coords_mask

            if not hasattr(self, "_mask_check_printed"):
                mismatch = (waveforms_mask ^ coords_mask).float().mean().item()
                print(f"[MASK CHECK] waveform/coord mismatch ratio: {mismatch:.4f}")
                if mismatch > 0:
                    print(
                        f"  → This was causing attention to see tokens without proper position embeddings!"
                    )
                self._mask_check_printed = True

            waveforms_flat = waveforms.view(-1, *waveforms.shape[2:])
            waveforms_emb_flat = self.waveform_model(waveforms_flat)
            waveforms_emb = waveforms_emb_flat.view(batch_size, max_stations, emb_dim)

            waveforms_emb = self.emb_layer_norm(waveforms_emb, mask=station_mask)

            if not alternative_coords_embedding:
                coords_emb = self.coords_emb(metadata, mask=station_mask)
                emb = (
                    waveforms_emb + coords_emb
                )
            else:
                concat = torch.cat(
                    [waveforms_emb, metadata], dim=-1
                )
                if (
                    self.proj_alt is not None
                ):  # transformer path - project back to emb_dim
                    emb = self.proj_alt(concat)
                else:  # skip_transformer path - already handled by mlp_input_length
                    emb = concat

            if hasattr(self, "add_event_token") and self.add_event_token is not None:
                emb = self.add_event_token(emb)  # Adds event token automatically

                event_mask = torch.ones(
                    batch_size, 1, dtype=torch.bool, device=waveforms.device
                )
                mask = torch.cat([event_mask, station_mask], dim=1)
            else:
                mask = station_mask

            if n_pga_targets > 0 and len(inputs) >= 3:
                pga_targets = inputs[2]  # (batch, n_pga_targets, 3)
                batch_size = emb.shape[0]
                emb_positions = emb.shape[1]  # max_stations + 1 (if event token)
                pga_positions = n_pga_targets

                att_mask_stations = torch.ones(
                    batch_size, emb_positions, device=emb.device, dtype=torch.bool
                )
                att_mask_pga = torch.zeros(
                    batch_size, pga_positions, device=emb.device, dtype=torch.bool
                )
                att_mask = torch.cat([att_mask_stations, att_mask_pga], dim=1)

                pga_targets_mask = (pga_targets != 0).any(
                    dim=2
                )  # (batch, n_pga_targets)

                pga_emb_out = self.pga_emb(
                    pga_targets, mask=pga_targets_mask
                )  # (batch, n_pga_targets, emb_dim)

                emb = torch.cat(
                    [emb, pga_emb_out], dim=1
                )  # (batch, max_stations+1+n_pga_targets, emb_dim)

                mask = torch.cat([mask, pga_targets_mask], dim=1)

            if self.skip_transformer:
                emb_flat = emb.view(
                    -1, emb.shape[-1]
                )  # Flatten for TimeDistributed effect
                emb_mlp_flat = self.skip_transformer_mlp(emb_flat)
                emb = emb_mlp_flat.view(emb.shape[0], emb.shape[1], -1)  # Reshape back

                emb = self.global_max_pool(emb, mask=mask)
            else:
                if n_pga_targets > 0 and len(inputs) >= 3:
                    emb = self.transformer(emb, att_mask=att_mask, mask=mask)
                else:
                    emb = self.transformer(emb, mask=mask)

            outputs = []

            if not no_event_token:
                if self.skip_transformer:
                    event_emb = emb  # Already pooled to single vector
                else:
                    event_emb = emb[:, 0, :]  # Extract event token

                mag_embedding = self.mlp_mag(event_emb)
                out = self.output_model(mag_embedding)
                outputs.append(out)

                loc_embedding = self.mlp_loc(event_emb)
                out_loc = self.output_model_loc(loc_embedding)
                outputs.append(out_loc)

            if n_pga_targets > 0:
                pga_emb_extracted = emb[
                    :, -n_pga_targets:, :
                ]  # Extract last n_pga_targets embeddings

                pga_emb_flat = pga_emb_extracted.contiguous().view(-1, emb_dim)
                pga_processed_flat = self.mlp_pga(pga_emb_flat)
                pga_processed = pga_processed_flat.view(batch_size, n_pga_targets, -1)

                output_pga_flat = self.output_model_pga(
                    pga_processed_flat
                )  # (B*T, M, 3)
                M = self.output_model_pga.n  # pga_mixture
                output_pga = output_pga_flat.view(batch_size, n_pga_targets, M, 3)
                outputs.append(output_pga)

            return outputs

    full_model = FullModel()

    return single_station_model, full_model


class MultiHeadSelfAttention(nn.Module):
    """PyTorch reimplementation of TEAM's MultiHeadSelfAttention layer
    Following TEAM's exact structure with build() method pattern"""

    def __init__(
        self,
        n_heads,
        infinity=1e6,
        att_masking=False,
        kernel_initializer=None,
        att_dropout=0.0,
        **kwargs,
    ):
        super(MultiHeadSelfAttention, self).__init__()
        self.n_heads = n_heads
        self.infinity = infinity
        self.att_masking = att_masking
        self.kernel_initializer = kernel_initializer or {"minval": -1.2, "maxval": 1.2}
        self.att_dropout = att_dropout

        self.d_key = None
        self.stations = None
        self.q_proj = None
        self.k_proj = None
        self.v_proj = None
        self.o_proj = None
        self._built = False

    def build(self, input_shape, device=None, dtype=None):
        """TEAM's build method pattern with device and dtype support"""
        if isinstance(input_shape, torch.Size):
            input_shape = tuple(input_shape)
        if isinstance(input_shape, int):
            raise RuntimeError(
                f"Attention.build expected a shape, got int: {input_shape}"
            )

        n_heads = self.n_heads
        d_model = input_shape[-1]  # Embedding dim
        self.stations = input_shape[-2]  # Sequence length (stations)
        assert d_model % n_heads == 0
        d_key = d_model // n_heads  # = d_query = d_val
        self.d_key = d_key

        if device is None:
            device = torch.device("cpu")
        if dtype is None:
            dtype = torch.float32

        self.q_proj = nn.Parameter(
            torch.empty(d_model, d_key * n_heads, dtype=dtype, device=device)
        )
        self.k_proj = nn.Parameter(
            torch.empty(d_model, d_key * n_heads, dtype=dtype, device=device)
        )
        self.v_proj = nn.Parameter(
            torch.empty(d_model, d_key * n_heads, dtype=dtype, device=device)
        )
        self.o_proj = nn.Parameter(
            torch.empty(d_key * n_heads, d_model, dtype=dtype, device=device)
        )

        minval = self.kernel_initializer["minval"]
        maxval = self.kernel_initializer["maxval"]
        nn.init.uniform_(self.q_proj, minval, maxval)
        nn.init.uniform_(self.k_proj, minval, maxval)
        nn.init.uniform_(self.v_proj, minval, maxval)
        nn.init.uniform_(self.o_proj, minval, maxval)

        self._built = True

    def call(self, x, mask=None):
        """Follows TEAM's call method"""
        d_key = self.d_key
        n_heads = self.n_heads

        if self.att_masking and isinstance(x, (list, tuple)):
            att_mask = x[1]
            x = x[0]
        else:
            att_mask = None

        q = torch.matmul(x, self.q_proj)
        q = q.view(-1, self.stations, d_key, n_heads)
        q = q.permute(0, 3, 1, 2)

        k = torch.matmul(x, self.k_proj)
        k = k.view(-1, self.stations, d_key, n_heads)
        k = k.permute(0, 3, 2, 1)

        score = torch.matmul(q, k) / np.sqrt(d_key)

        if mask is not None:
            mask_bool = mask.bool()  # Ensure boolean type
            inv_mask = (
                (~mask_bool).float().unsqueeze(-1).unsqueeze(-1)
            )  # (batch, stations, 1, 1)
            mask_B = inv_mask.permute(0, 2, 3, 1)  # (batch, 1, 1, stations)
            score = score - mask_B * self.infinity

        if att_mask is not None:
            att_mask_bool = att_mask.bool()  # Ensure boolean type
            inv_mask = (
                (~att_mask_bool).float().unsqueeze(-1).unsqueeze(-1)
            )  # (batch, stations, 1, 1)
            mask_B = inv_mask.permute(0, 2, 3, 1)  # (batch, 1, 1, stations)
            score = score - mask_B * self.infinity

        score = torch.softmax(score, dim=-1)

        if self.att_dropout > 0:
            score = torch.nn.functional.dropout(
                score, p=self.att_dropout, training=self.training
            )

        v = torch.matmul(x, self.v_proj)
        v = v.view(-1, self.stations, d_key, n_heads)
        v = v.permute(0, 3, 1, 2)

        o = torch.matmul(score, v)
        o = o.permute(0, 2, 1, 3)
        o = o.contiguous().view(-1, self.stations, n_heads * d_key)
        o = torch.matmul(o, self.o_proj)

        if mask is not None:
            mask_float = mask.float().unsqueeze(-1)
            o = torch.abs(o * mask_float)

        return o

    def forward(self, x, mask=None):
        if not self._built:
            if self.att_masking and isinstance(x, (list, tuple)):
                x0 = x[0]  # the actual embeddings tensor
                self.build(x0.shape, device=x0.device, dtype=x0.dtype)
            else:
                self.build(x.shape, device=x.device, dtype=x.dtype)

        return self.call(x, mask)


def gelu(x):
    """PyTorch reimplementation of TEAM's gelu activation function
    TEAM: return 0.5*x*(1+tf.tanh(np.sqrt(2/np.pi)*(x+0.044715*tf.pow(x, 3))))"""
    return (
        0.5
        * x
        * (1 + torch.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * torch.pow(x, 3))))
    )


def mixture_density_loss_unstable(
    y_true, y_pred, eps=1e-6, d=1, mean=True, print_shapes=False
):
    """Mixture density loss computed in linear probability space.

    Multiplies the Gaussian densities before taking the log, so it can
    underflow to zero.
    """
    if print_shapes:
        print(f"True: {y_true.shape}")
        print(f"Pred: {y_pred.shape}")

    alpha = y_pred[:, :, 0]  # (B, M)

    density = torch.ones_like(alpha)  # (B, M)

    for j in range(d):
        mu = y_pred[:, :, j + 1]  # (B, M)
        sigma = y_pred[:, :, j + 1 + d]  # (B, M)
        sigma = sigma.clamp(min=eps)

        if y_true.dim() == 3:
            y_j = y_true[:, j, :]
        else:
            y_j = y_true[:, j].unsqueeze(1)

        gaussian = (1.0 / (np.sqrt(2 * np.pi) * sigma)) * torch.exp(
            -((y_j - mu) ** 2) / (2 * sigma**2)
        )
        density = density * gaussian  # Product across dimensions (can underflow!)

    density = torch.sum(density * alpha, dim=1) + eps  # (B,)
    loss = -torch.log(density)

    return loss.mean() if mean else loss



# stable=False is the default deliberately: the unstable formulation is what the
# published models were trained with, so changing it changes their semantics.
def mixture_density_loss(
    y_true, y_pred, eps=1e-6, d=1, mean=True, print_shapes=False, stable=False
):
    """Negative log-likelihood of a mixture density network output.

    stable: log-space formulation if True; the linear-space one, which can
    underflow, if False (the default).
    """
    if not stable:
        return mixture_density_loss_unstable(y_true, y_pred, eps, d, mean, print_shapes)

    if print_shapes:
        print(f"True: {y_true.shape}")
        print(f"Pred: {y_pred.shape}")

    alpha = y_pred[:, :, 0]  # (B, M)
    log_alpha = torch.log(alpha.clamp(min=eps))  # Stable log computation

    log_comp = torch.zeros_like(alpha)  # (B, M)

    for j in range(d):
        mu = y_pred[:, :, j + 1]  # (B, M)
        sigma = y_pred[:, :, j + 1 + d]  # (B, M)
        sigma = sigma.clamp(min=eps)

        if y_true.dim() == 3:  # (B, d, 1)
            y_j = y_true[:, j, :]  # (B, 1)
        else:  # (B, d)
            y_j = y_true[:, j].unsqueeze(1)  # (B, 1)

        log_comp = log_comp + (
            -0.5 * ((y_j - mu) / sigma) ** 2
            - torch.log(sigma)
            - 0.5 * np.log(2 * np.pi)
        )

    log_mix = torch.logsumexp(log_alpha + log_comp, dim=1)  # (B,)

    nll = -log_mix
    return nll.mean() if mean else nll


def exp_folded_norm(mu, sigma):
    return sigma * np.sqrt(2 / np.pi) * torch.exp(
        -(mu**2) / (2 * sigma**2 + 1e-10)
    ) + mu * torch.erf(mu / ((sigma + 1e-10) * math.sqrt(2)))


def mixture_density_crps(y_true, y_pred, eps=1e-6, d=1, mean=True, **kwargs):
    """
    Negative CRPS loss for a 1-D Gaussian mixture (d must be 1).
 
    """
    if d != 1:
        raise ValueError("mixture_density_crps only supports d=1 (univariate CRPS)")

    alpha = y_pred[:, :, 0]  # (B, M)
    mu = y_pred[:, :, 1]  # (B, M)
    sigma = y_pred[:, :, 2].clamp(min=eps)  # (B, M)

    if y_true.dim() == 3:
        y_true_1d = y_true[:, 0, 0]
    elif y_true.dim() == 2:
        y_true_1d = y_true[:, 0]
    else:
        y_true_1d = y_true

    y_true_exp = y_true_1d.unsqueeze(
        -1
    )  # (B, 1)  — matches mdn_negative_crps unsqueeze

    cross_alpha = alpha.unsqueeze(-2) * alpha.unsqueeze(-1)  # (B, M, M)
    cross_mu = mu.unsqueeze(-2) - mu.unsqueeze(-1)  # (B, M, M)
    cross_sigma = torch.sqrt(
        sigma.unsqueeze(-2) ** 2 + sigma.unsqueeze(-1) ** 2 + 1e-10
    )  # (B, M, M)

    left = (
        (cross_alpha * exp_folded_norm(cross_mu, cross_sigma)).sum(-1).sum(-1)
    )  # (B,)
    right = (alpha * exp_folded_norm(mu - y_true_exp, sigma)).sum(-1)  # (B,)

    crps = right - 0.5 * left  # positive CRPS per sample (≥ 0), to minimize
    return crps.mean() if mean else crps


def dirichlet_prior(alpha, gamma=0, eps=1e-4):
    """Log of a Dirichlet prior on mixture weights to avoid mode-collapse."""
    return -gamma * torch.mean(torch.sum(torch.log(alpha + eps), dim=1))


def sigma_regularization(sigma, gamma_sigma=0, eps=1e-4):
    """Log-barrier regularization on mixture sigmas to prevent sigma collapse."""
    return -gamma_sigma * torch.mean(torch.log(sigma + eps))


def time_distributed_loss(
    y_true,
    y_pred,
    loss_func,
    norm=1,
    mean=True,
    summation=True,
    d=None,
    kwloss={},
    debug=False,
    mask=None,
):
    """
    Supports:
      y_pred shape (B, S, M, 1+2d)  # mixtures kept separate (TEAM original)
      y_pred shape (B, S, F)        # mixtures flattened to F = M*(1+2d)
    """
    if debug:
        print(
            f"[time_distributed_loss] Input shapes: y_true={y_true.shape}, y_pred={y_pred.shape}"
        )

    if y_true.dim() == 4 and y_true.size(-1) == 1:
        y_true = y_true.squeeze(-1)  # (B, S, d)
    if y_true.dim() == 2:  # (B, S) -> (B, S, 1)
        y_true = y_true.unsqueeze(-1)

    if debug:
        print(f"[time_distributed_loss] After normalization: y_true={y_true.shape}")

    if d is None:
        d = y_true.shape[-1]

    feats_per_mix = 1 + 2 * d

    if y_pred.dim() == 4:
        B, S, M, F = y_pred.shape
        assert F == feats_per_mix, f"Expected last dim {feats_per_mix}, got {F}"

        y_true_flat = y_true.reshape(B * S, d, 1)  # (B*S, d, 1)
        y_pred_flat = y_pred.reshape(B * S, M, F)  # (B*S, M, 1+2d)

        loss = loss_func(y_true_flat, y_pred_flat, d=d, **kwloss)  # (B*S,)
        loss = loss.reshape(B, S)

    elif y_pred.dim() == 3:
        B, S, F = y_pred.shape
        assert (
            F % feats_per_mix == 0
        ), f"Pred last dim {F} not divisible by {feats_per_mix}"
        M = F // feats_per_mix

        y_true_flat = y_true.reshape(B * S, d, 1)  # (B*S, d, 1)
        y_pred_flat = y_pred.reshape(B * S, M, feats_per_mix)

        loss = loss_func(y_true_flat, y_pred_flat, d=d, **kwloss)  # (B*S,)
        loss = loss.reshape(B, S)

    else:
        raise ValueError(f"Unsupported y_pred.ndim={y_pred.dim()}, expected 3 or 4")

    if mask is not None:
        mask_float = mask.float()  # (B, S)
        loss = loss * mask_float  # Zero out padded positions

        if debug:
            valid_ratio = mask_float.mean().item()
            print(f"[time_distributed_loss] Valid ratio: {valid_ratio:.4f} (S={S})")
            if valid_ratio < 0.9:
                print(
                    f"  WARNING: {(1-valid_ratio)*100:.1f}% of timesteps are padded!"
                )

        denom = mask_float.sum(dim=1).clamp_min(
            1.0
        )  # (B,) - count of valid positions per sample
        loss = loss.sum(dim=1) / denom  # (B,) - mean over valid positions per sample

        if mean:
            return loss.mean()  # Mean over batch
        else:
            return loss.sum() if summation else loss

    if mean:
        return torch.mean(loss)

    loss = loss / norm
    if summation:
        loss = torch.sum(loss)
    return loss


class PointwiseFeedForward(nn.Module):
    def __init__(
        self,
        hidden_dim,
        kernel_initializer="glorot_uniform",
        bias_initializer="zeros",
        **kwargs,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.kernel_initializer = kernel_initializer
        self.bias_initializer = bias_initializer
        self.linear1 = None
        self.linear2 = None
        self._built = False

    def build(self, input_shape, device=None, dtype=None):
        input_dim = input_shape[-1]
        if device is None:
            device = torch.device("cpu")
        if dtype is None:
            dtype = torch.float32

        self.linear1 = nn.Linear(input_dim, self.hidden_dim, dtype=dtype, device=device)
        self.linear2 = nn.Linear(self.hidden_dim, input_dim, dtype=dtype, device=device)

        if self.kernel_initializer == "glorot_uniform":
            nn.init.xavier_uniform_(self.linear1.weight)
            nn.init.xavier_uniform_(self.linear2.weight)
        else:
            nn.init.kaiming_uniform_(self.linear1.weight, nonlinearity="linear")
            nn.init.kaiming_uniform_(self.linear2.weight, nonlinearity="linear")

        if self.bias_initializer == "zeros":
            nn.init.zeros_(self.linear1.bias)
            nn.init.zeros_(self.linear2.bias)
        elif self.bias_initializer == "ones":
            nn.init.ones_(self.linear1.bias)
            nn.init.ones_(self.linear2.bias)

        self._built = True

    def call(self, x, mask=None):
        x = gelu(self.linear1(x))  # nn.Linear already adds its bias
        x = self.linear2(x)
        if mask is not None:
            x = x * mask.float().unsqueeze(-1)
        return x

    def forward(self, x, mask=None):
        if not self._built:
            input_shape = x.shape
            device = x.device
            self.build(input_shape, device=device, dtype=x.dtype)

        return self.call(x, mask)


class LayerNormalization(nn.Module):
    """PyTorch reimplementation of TEAM's LayerNormalization layer
    Following TEAM's exact structure with build() method pattern"""

    def __init__(self, eps=1e-5, **kwargs):
        super(LayerNormalization, self).__init__()
        self.eps = eps

        self.bias = None
        self.weight = None
        self._built = False

    def build(self, input_shape, device=None, dtype=None):
        """TEAM's build method pattern"""
        feature_dim = input_shape[-1]

        if device is None:
            device = torch.device("cpu")
        if dtype is None:
            dtype = torch.float32

        self.bias = nn.Parameter(torch.zeros(feature_dim, dtype=dtype, device=device))
        self.weight = nn.Parameter(torch.ones(feature_dim, dtype=dtype, device=device))

        self._built = True

    def call(self, x, mask=None):
        """Follows TEAM's call method"""
        m = torch.mean(x, dim=-1, keepdim=True)

        s = torch.mean(torch.square(x - m), dim=-1, keepdim=True)

        z = (x - m) / torch.sqrt(s + self.eps)

        output = self.weight * z + self.bias

        if mask is not None:
            mask_float = mask.float().unsqueeze(-1)
            output *= mask_float

        return output

    def forward(self, x, mask=None):
        if not self._built:
            input_shape = x.shape
            self.build(
                input_shape, device=x.device, dtype=x.dtype
            )  # Pass device and dtype info

        return self.call(x, mask)



class GlobalMaxPooling1DMasked(nn.Module):
    """PyTorch reimplementation of TEAM's GlobalMaxPooling1DMasked layer
    Performs global max pooling along sequence dimension with masking support"""

    def __init__(self):
        super(GlobalMaxPooling1DMasked, self).__init__()
        self.pseudo_infty = 1000

    def forward(self, x, mask=None):
        """Follows TEAM's call method"""
        if mask is not None:
            mask_expanded = (
                (~mask).float().unsqueeze(-1)
            )  # Convert bool mask to float and expand
            x = (
                x - mask_expanded * self.pseudo_infty
            )  # Set masked positions to very negative values
            return torch.max(x, dim=1)[0]  # Max along sequence dimension
        else:
            return torch.max(x, dim=1)[0]  # Standard max pooling


class AddEventToken(nn.Module):
    """PyTorch reimplementation of TEAM's AddEventToken layer"""

    def __init__(self, fixed=True, init_range=None, **kwargs):
        super(AddEventToken, self).__init__()
        self.fixed = fixed
        self.emb = None
        self.init_range = init_range
        self._built = False

    def build(self, input_shape):
        """Follows TEAM's build method"""
        if not self.fixed:
            embedding_dim = input_shape[2]  # Last dimension
            if self.init_range is None:
                self.emb = nn.Parameter(torch.ones(embedding_dim))
            else:
                self.emb = nn.Parameter(torch.zeros(embedding_dim))
                nn.init.uniform_(self.emb, -self.init_range, self.init_range)
        self._built = True

    def forward(self, x, mask=None):
        """Follows TEAM's call method"""
        if not self._built:
            self.build(x.shape)

        pad = torch.ones_like(x[:, :1, :])  # (batch, 1, embedding_dim)

        if self.emb is not None:
            pad = pad * self.emb  # Broadcast emb across batch dimension

        x = torch.cat([pad, x], dim=1)  # Concatenate along sequence dimension
        return x


class PositionEmbedding(nn.Module):
    """PyTorch reimplementation of TEAM's PositionEmbedding class
    Following TEAM's exact structure and mathematical formulations"""

    def __init__(
        self,
        wavelengths,
        emb_dim,
        borehole=False,
        rotation=None,
        rotation_anchor=None,
        rotation_per_wavelength=False,
        **kwargs,
    ):
        super(PositionEmbedding, self).__init__()
        self.wavelengths = wavelengths  # Format: [(min_lat, max_lat), (min_lon, max_lon), (min_depth, max_depth)]
        self.emb_dim = emb_dim
        self.borehole = borehole
        self.rotation = rotation
        self.rotation_anchor = rotation_anchor
        self.rotation_per_wavelength = rotation_per_wavelength

        if rotation is not None and rotation_anchor is None:
            raise ValueError(
                "Rotations in the positional embedding require a rotation anchor"
            )

        if rotation_per_wavelength and rotation_anchor is None:
            raise ValueError("rotation_per_wavelength requires a rotation anchor")

        if rotation is not None:
            c, s = np.cos(rotation), np.sin(rotation)
            self.rotation_matrix = nn.Parameter(
                torch.tensor([[c, -s], [s, c]], dtype=torch.float32),
                requires_grad=False,
            )
        else:
            self.rotation_matrix = None

        min_lat, max_lat = wavelengths[0]
        min_lon, max_lon = wavelengths[1]
        min_depth, max_depth = wavelengths[2]
        assert emb_dim % 10 == 0
        if borehole:
            assert emb_dim % 20 == 0

        lat_dim = emb_dim // 5
        lon_dim = emb_dim // 5
        depth_dim = emb_dim // 10
        if borehole:
            depth_dim = emb_dim // 20

        self.lat_coeff = (
            2
            * np.pi
            * 1.0
            / min_lat
            * ((min_lat / max_lat) ** (np.arange(lat_dim) / lat_dim))
        )
        self.lon_coeff = (
            2
            * np.pi
            * 1.0
            / min_lon
            * ((min_lon / max_lon) ** (np.arange(lon_dim) / lon_dim))
        )
        self.depth_coeff = (
            2
            * np.pi
            * 1.0
            / min_depth
            * ((min_depth / max_depth) ** (np.arange(depth_dim) / depth_dim))
        )

        self.lat_coeff = nn.Parameter(
            torch.tensor(self.lat_coeff, dtype=torch.float32), requires_grad=False
        )
        self.lon_coeff = nn.Parameter(
            torch.tensor(self.lon_coeff, dtype=torch.float32), requires_grad=False
        )
        self.depth_coeff = nn.Parameter(
            torch.tensor(self.depth_coeff, dtype=torch.float32), requires_grad=False
        )

        if rotation_per_wavelength:
            # One orientation per frequency band. Latitude and longitude are
            # otherwise encoded on the same two axes at every wavelength, so the
            # ringing from the finite frequency set lines up into a lat/lon grid.
            # Giving each band its own axes makes that ringing incoherent between
            # bands instead of additive. lat_dim == lon_dim, so one angle per
            # band serves both. Golden-angle rather than evenly spaced: band
            # index is also frequency index, so a linear ramp hands every
            # high-frequency band an angle near zero, and those are the bands
            # that produce the visible fine structure.
            phi = (np.sqrt(5.0) - 1.0) / 2.0
            angles = np.pi * ((np.arange(lat_dim) * phi) % 1.0)
            self.band_cos = nn.Parameter(
                torch.tensor(np.cos(angles), dtype=torch.float32),
                requires_grad=False,
            )
            self.band_sin = nn.Parameter(
                torch.tensor(np.sin(angles), dtype=torch.float32),
                requires_grad=False,
            )
        else:
            self.band_cos = None
            self.band_sin = None

        self.original_depth_dim = depth_dim

        lat_sin_mask = np.arange(emb_dim) % 5 == 0
        lat_cos_mask = np.arange(emb_dim) % 5 == 1
        lon_sin_mask = np.arange(emb_dim) % 5 == 2
        lon_cos_mask = np.arange(emb_dim) % 5 == 3
        depth_sin_mask = np.arange(emb_dim) % 10 == 4
        depth_cos_mask = np.arange(emb_dim) % 10 == 9

        mask = np.zeros(emb_dim)
        mask[lat_sin_mask] = np.arange(lat_dim)
        mask[lat_cos_mask] = lat_dim + np.arange(lat_dim)
        mask[lon_sin_mask] = 2 * lat_dim + np.arange(lon_dim)
        mask[lon_cos_mask] = 2 * lat_dim + lon_dim + np.arange(lon_dim)
        if borehole:
            depth_dim *= 2
        mask[depth_sin_mask] = 2 * lat_dim + 2 * lon_dim + np.arange(depth_dim)
        mask[depth_cos_mask] = (
            2 * lat_dim + 2 * lon_dim + depth_dim + np.arange(depth_dim)
        )

        self.mask = nn.Parameter(
            torch.tensor(mask.astype("int64")), requires_grad=False
        )
        self.fake_borehole = False

    def build(self, input_shape):
        """TEAM's build method pattern"""
        if input_shape[-1] == 3:
            self.fake_borehole = True

    def call(self, x, mask=None):
        """Follows TEAM's call method"""
        if self.rotation_per_wavelength:
            lat_base = x[:, :, 0]
            lon_base = x[:, :, 1] * torch.cos(
                lat_base * np.pi / 180
            )  # Mercator projection correction

            lat_base = lat_base - self.rotation_anchor[0]
            anchor_cos = math.cos(math.radians(self.rotation_anchor[0]))
            lon_base = lon_base - self.rotation_anchor[1] * anchor_cos

            lat_c = lat_base.unsqueeze(-1)
            lon_c = lon_base.unsqueeze(-1)
            lat_base = (
                lat_c * self.band_cos - lon_c * self.band_sin
            ) * self.lat_coeff
            lon_base = (
                lat_c * self.band_sin + lon_c * self.band_cos
            ) * self.lon_coeff
            depth_base = x[:, :, 2:3] * self.depth_coeff
        elif self.rotation is not None:
            lat_base = x[:, :, 0]
            lon_base = x[:, :, 1]
            lon_base = lon_base * torch.cos(
                lat_base * np.pi / 180
            )  # Mercator projection correction

            lat_base = lat_base - self.rotation_anchor[0]
            anchor_cos = math.cos(math.radians(self.rotation_anchor[0]))
            lon_base = lon_base - self.rotation_anchor[1] * anchor_cos

            latlon = torch.stack([lat_base, lon_base], dim=-1)
            rotated = torch.matmul(latlon, self.rotation_matrix)

            lat_base = rotated[:, :, 0:1] * self.lat_coeff
            lon_base = rotated[:, :, 1:2] * self.lon_coeff
            depth_base = x[:, :, 2:3] * self.depth_coeff
        else:
            lat_base = x[:, :, 0:1] * self.lat_coeff
            lon_base = x[:, :, 1:2] * self.lon_coeff
            depth_base = x[:, :, 2:3] * self.depth_coeff

        if self.borehole:
            # Detected per call: PGA targets are always 3-dim, even in a
            # borehole model, so a value cached at build time would reflect
            # whichever input was seen first and be wrong for the other.
            fake_borehole = self.fake_borehole or x.shape[-1] == 3
            if fake_borehole:
                depth_coeff_single = self.depth_coeff[: self.original_depth_dim]
                depth_base = x[:, :, 2:3] * depth_coeff_single * 0
                depth2_base = x[:, :, 2:3] * depth_coeff_single
            else:
                depth_coeff_single = self.depth_coeff[: self.original_depth_dim]
                depth2_base = x[:, :, 3:4] * depth_coeff_single
            output = torch.cat(
                [
                    torch.sin(lat_base),
                    torch.cos(lat_base),
                    torch.sin(lon_base),
                    torch.cos(lon_base),
                    torch.sin(depth_base),
                    torch.cos(depth_base),
                    torch.sin(depth2_base),
                    torch.cos(depth2_base),
                ],
                dim=-1,
            )
        else:
            output = torch.cat(
                [
                    torch.sin(lat_base),
                    torch.cos(lat_base),
                    torch.sin(lon_base),
                    torch.cos(lon_base),
                    torch.sin(depth_base),
                    torch.cos(depth_base),
                ],
                dim=-1,
            )

        output = torch.gather(
            output,
            -1,
            self.mask.unsqueeze(0)
            .unsqueeze(0)
            .expand(output.shape[0], output.shape[1], -1),
        )

        if mask is not None:
            mask_float = mask.float().unsqueeze(-1)
            output = output * mask_float  # Zero out all masked elements

        return output

    def forward(self, x, mask=None):
        if not hasattr(self, "_built_pos_emb") or not self._built_pos_emb:
            input_shape = x.shape
            self.build(input_shape)
            self._built_pos_emb = True

        return self.call(x, mask)

    def compute_output_shape(self, input_shape):
        """TEAM's compute_output_shape method"""
        return input_shape[:-1] + (self.emb_dim,)


class Transformer(nn.Module):
    """PyTorch reimplementation of TEAM's Transformer class
    Following TEAM's exact structure and architecture pattern"""

    def __init__(
        self,
        max_stations=32,
        emb_dim=500,
        layers=6,
        att_masking=False,
        hidden_dropout=0.0,
        mad_params={},
        ffn_params={},
        norm_params={},
    ):
        super(Transformer, self).__init__()
        self.max_stations = max_stations
        self.emb_dim = emb_dim
        self.layers = layers
        self.att_masking = att_masking
        self.hidden_dropout = hidden_dropout

        self.blocks = nn.ModuleList()
        for _ in range(layers):
            mad_params_clean = mad_params.copy()
            mad_params_clean.pop("att_masking", None)
            attention_layer = MultiHeadSelfAttention(
                att_masking=att_masking, **mad_params_clean
            )
            ffn_layer = PointwiseFeedForward(**ffn_params)
            norm1_layer = LayerNormalization(**norm_params)
            norm2_layer = LayerNormalization(**norm_params)

            block = nn.ModuleDict(
                {
                    "attention": attention_layer,
                    "ffn": ffn_layer,
                    "norm1": norm1_layer,
                    "norm2": norm2_layer,
                }
            )
            self.blocks.append(block)

        if hidden_dropout > 0:
            self.dropout = nn.Dropout(hidden_dropout)
        else:
            self.dropout = None

    def forward(self, x, att_mask=None, mask=None):
        """Follows TEAM's forward pass"""
        for block in self.blocks:
            attention_layer = block["attention"]
            ffn_layer = block["ffn"]
            norm1_layer = block["norm1"]
            norm2_layer = block["norm2"]

            if self.att_masking and att_mask is not None:
                modified_x = attention_layer([x, att_mask], mask=mask)
            else:
                modified_x = attention_layer(x, mask=mask)

            if self.dropout is not None:
                modified_x = self.dropout(modified_x)

            x = norm1_layer(x + modified_x, mask=mask)

            modified_x = ffn_layer(x, mask=mask)

            if self.dropout is not None:
                modified_x = self.dropout(modified_x)

            x = norm2_layer(x + modified_x, mask=mask)

        return x


class AddConstantToMixture(nn.Module):
    """PyTorch reimplementation of TEAM's AddConstantToMixture layer
    Adds bias constants to mixture outputs - identical structure and variable names"""

    def __init__(self, **kwargs):
        super(AddConstantToMixture, self).__init__()

    def forward(self, x, mask=None):
        """Follows TEAM's call method"""
        mix, const = x
        const = const.unsqueeze(-1)
        alpha = mix[..., 0]
        mu_base = mix[..., 1]
        mu = mu_base + const.squeeze(-1)  # Add const but keep original shape
        sigma = mix[..., 2]
        output = torch.stack(
            [alpha, mu, sigma], dim=-1
        )

        if mask is not None:
            mask = mask.float()
            while mask.dim() < output.dim():
                mask = mask.unsqueeze(-1)
            output *= mask
        return output


class Masking_nd(nn.Module):
    """PyTorch reimplementation of TEAM's Masking_nd layer
    Multi-dimensional masking for waveforms - identical structure and variable names"""

    def __init__(self, mask_value=0.0, axis=-1, nodim=False, **kwargs):
        super(Masking_nd, self).__init__()
        self.supports_masking = True
        self.mask_value = mask_value
        self.axis = axis
        self.nodim = nodim

    def compute_mask(self, inputs, mask=None):
        """Follows TEAM's compute_mask"""
        if self.nodim:
            output_mask = torch.ne(
                inputs, self.mask_value
            )
        else:
            output_mask = torch.any(
                torch.ne(inputs, self.mask_value), dim=self.axis
            )
        return output_mask

    def forward(self, inputs):
        """Follows TEAM's call method"""
        boolean_mask = torch.any(
            torch.ne(inputs, self.mask_value), dim=self.axis, keepdim=True
        )
        return (
            inputs * boolean_mask.float()
        )


class GetMask(nn.Module):
    """PyTorch reimplementation of TEAM's GetMask layer
    Extract masks from masked tensors - identical structure and variable names"""

    def __init__(self, **kwargs):
        super(GetMask, self).__init__()

    def forward(self, x, mask=None):
        """Follows TEAM's call method"""
        return mask


class EnsembleEvaluateModel:
    """PyTorch reimplementation of TEAM's EnsembleEvaluateModel
    Handles ensemble of transformer models for evaluation"""

    def __init__(
        self, config, max_ensemble_size=None, loss_limit=None, n_datasets=1, data=None
    ):
        self.config = config
        self.ensemble = config.get("ensemble", 1)
        true_ensemble_size = self.ensemble
        if max_ensemble_size is not None:
            self.ensemble = min(self.ensemble, max_ensemble_size)
        self.models = []
        for ens_id in range(self.ensemble):
            model_params = config["model_params"].copy()
            if config["training_params"].get("ensemble_rotation", False):
                model_params["rotation"] = np.pi / 4 * ens_id / (true_ensemble_size - 1)
            trace_length = data["waveforms"][0].shape[1] if data is not None else 3000
            model_params.pop("n_datasets", None)
            _, model = build_transformer_model(
                **model_params, trace_length=trace_length, n_datasets=n_datasets
            )
            self.models += [model]
        self.loss_limit = loss_limit

    def predict_generator(self, generator, **kwargs):
        """PyTorch equivalent of predict_generator, using model_predict."""
        from evaluate_strict import model_predict  # imported here to avoid a circular import

        preds = [model_predict(model, generator) for model in self.models]
        return self.merge_preds(preds)

    def predict(self, inputs):
        """PyTorch predict method"""
        preds = []
        for model in self.models:
            model.eval()
            with torch.no_grad():
                if isinstance(inputs, (list, tuple)):
                    torch_inputs = [
                        (
                            torch.from_numpy(x)
                            .float()
                            .to(next(model.parameters()).device)
                            if isinstance(x, np.ndarray)
                            else x
                        )
                        for x in inputs
                    ]
                else:
                    torch_inputs = (
                        torch.from_numpy(inputs)
                        .float()
                        .to(next(model.parameters()).device)
                    )

                outputs = model(torch_inputs)

                if isinstance(outputs, (list, tuple)):
                    outputs = [out.cpu().numpy() for out in outputs]
                else:
                    outputs = outputs.cpu().numpy()

                preds.append(outputs)

        return self.merge_preds(preds)

    @staticmethod
    def merge_preds(preds):
        """Follows TEAM's merge_preds"""
        merged_preds = []

        if isinstance(preds[0], list):
            iter = range(len(preds[0]))
        else:
            iter = [-1]

        for i in iter:  # Iterate over mag, loc, pga, ...
            if i != -1:
                pred_item = np.concatenate([x[i] for x in preds], axis=-2)
            else:
                pred_item = np.concatenate(preds, axis=-2)
            if len(pred_item.shape) == 3:
                pred_item[:, :, 0] /= np.sum(pred_item[:, :, 0], axis=-1, keepdims=True)
            elif len(pred_item.shape) == 4:
                pred_item[:, :, :, 0] /= np.sum(
                    pred_item[:, :, :, 0], axis=-1, keepdims=True
                )
            else:
                raise ValueError("Encountered prediction of unexpected shape")
            merged_preds += [pred_item]

        if len(merged_preds) == 1:
            return merged_preds[0]
        else:
            return merged_preds

    def load_weights(self, weights_path):
        """Follows TEAM's load_weights"""
        import pickle

        tmp_models = self.models
        self.models = []
        removed_models = 0
        for ens_id, model in enumerate(tmp_models):
            if self.loss_limit is not None:
                hist_path = os.path.join(weights_path, f"{ens_id}", "hist.pkl")
                with open(hist_path, "rb") as f:
                    hist = pickle.load(f)
                if np.min(hist["val_loss"]) > self.loss_limit:
                    removed_models += 1
                    continue

            tmp_weights_path = os.path.join(weights_path, f"{ens_id}")
            weight_file = sorted(
                [
                    x
                    for x in os.listdir(tmp_weights_path)
                    if x.startswith("event") and x.endswith(".pth")
                ]
            )[-1]
            weight_file = os.path.join(tmp_weights_path, weight_file)

            checkpoint = torch.load(weight_file, map_location="cpu")
            model.load_state_dict(checkpoint)

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)

            self.models += [model]

        if removed_models > 0:
            print(f"Removed {removed_models} models not fulfilling loss limit")
