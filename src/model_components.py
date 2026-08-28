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
Flexible, configuration-driven model components
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math


class FlexibleMLP(nn.Module):
    """
    Fully configurable Multi-Layer Perceptron
    """

    def __init__(self, input_dim, config):
        super().__init__()

        dims = config.get("dims", [100, 50])
        activation = config.get("activation", "relu")
        last_activation = config.get(
            "last_activation", activation
        )  # defaults to `activation`; set explicitly in the config to override
        dropout = config.get(
            "dropout", 0.0
        )  # disabled by default; set in the config to enable
        use_batch_norm = config.get("batch_norm", False)
        layers = []
        current_dim = input_dim
        for i, next_dim in enumerate(dims):
            linear = nn.Linear(current_dim, next_dim)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)

            if use_batch_norm:
                layers.append(nn.BatchNorm1d(next_dim))

            if i < len(dims) - 1:
                layers.append(self._get_activation(activation))
            else:
                layers.append(self._get_activation(last_activation))

            if dropout > 0 and i < len(dims) - 1:
                layers.append(nn.Dropout(dropout))

            current_dim = next_dim

        self.network = nn.Sequential(*layers)
        self.output_dim = current_dim

    def _get_activation(self, activation):
        """Get activation function from string"""
        if activation == "relu":
            return nn.ReLU()
        elif activation == "gelu":
            return nn.GELU()
        elif activation == "sigmoid":
            return nn.Sigmoid()
        elif activation == "tanh":
            return nn.Tanh()
        elif activation == "softmax":
            return nn.Softmax(dim=-1)
        elif activation is None or activation == "linear":
            return nn.Identity()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x):
        return self.network(x)


class FlexibleConv2DPipeline(nn.Module):
    """
    Configurable 2D Convolutional Pipeline

    Config example:
    ```json
    {
        "layers": [
            {"filters": 8, "kernel": [5, 1], "stride": [5, 1], "activation": "relu"},
            {"filters": 32, "kernel": [16, 3], "stride": [1, 3], "activation": "relu"}
        ],
        "input_channels": 1
    }
    ```
    """

    def __init__(self, config, input_shape):
        super().__init__()

        layers_config = config.get("layers", [])
        input_channels = config.get("input_channels", 1)

        self.layers = nn.ModuleList()
        self.activations = []

        current_channels = input_channels
        current_height = input_shape[0]  # time dimension
        current_width = input_shape[1]  # channel dimension

        for layer_cfg in layers_config:
            filters = layer_cfg["filters"]
            kernel = layer_cfg.get("kernel", [3, 3])
            stride = layer_cfg.get("stride", [1, 1])
            padding = layer_cfg.get("padding", [0, 0])
            activation = layer_cfg.get("activation", "relu")

            conv = nn.Conv2d(
                current_channels,
                filters,
                kernel_size=tuple(kernel),
                stride=tuple(stride),
                padding=tuple(padding),
            )
            nn.init.xavier_uniform_(conv.weight)
            nn.init.zeros_(conv.bias)

            self.layers.append(conv)
            self.activations.append(self._get_activation(activation))

            current_height = (current_height + 2 * padding[0] - kernel[0]) // stride[
                0
            ] + 1
            current_width = (current_width + 2 * padding[1] - kernel[1]) // stride[
                1
            ] + 1
            current_channels = filters

        self.output_shape = (current_channels, current_height, current_width)

    def _get_activation(self, activation):
        if activation == "relu":
            return nn.ReLU()
        elif activation == "gelu":
            return nn.GELU()
        elif activation is None or activation == "linear":
            return nn.Identity()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x):
        for conv, activation in zip(self.layers, self.activations):
            x = activation(conv(x))
        return x


class FlexibleConv1DPipeline(nn.Module):
    """
    Configurable 1D Convolutional Pipeline

    Config example:
    ```json
    {
        "layers": [
            {"filters": 64, "kernel": 16, "activation": "relu", "maxpool": 2},
            {"filters": 128, "kernel": 16, "activation": "relu", "maxpool": 2},
            {"filters": 32, "kernel": 8, "activation": "relu", "maxpool": 2},
            {"filters": 32, "kernel": 8, "activation": "relu"},
            {"filters": 16, "kernel": 4, "activation": "relu"}
        ]
    }
    ```
    """

    def __init__(self, config, input_channels, input_length):
        super().__init__()

        layers_config = config.get("layers", [])

        self.layers = nn.ModuleList()
        self.activations = []
        self.poolings = []

        current_channels = input_channels
        current_length = input_length

        for layer_cfg in layers_config:
            filters = layer_cfg["filters"]
            kernel = layer_cfg.get("kernel", 3)
            stride = layer_cfg.get("stride", 1)
            padding = layer_cfg.get("padding", 0)
            activation = layer_cfg.get("activation", "relu")
            maxpool = layer_cfg.get("maxpool", None)

            conv = nn.Conv1d(
                current_channels,
                filters,
                kernel_size=kernel,
                stride=stride,
                padding=padding,
            )
            nn.init.xavier_uniform_(conv.weight)
            nn.init.zeros_(conv.bias)

            self.layers.append(conv)
            self.activations.append(self._get_activation(activation))

            current_length = (current_length + 2 * padding - kernel) // stride + 1
            current_channels = filters

            if maxpool is not None:
                pool = nn.MaxPool1d(maxpool)
                current_length = current_length // maxpool
            else:
                pool = None
            self.poolings.append(pool)

        self.output_channels = current_channels
        self.output_length = current_length
        self.output_features = current_channels * current_length

    def _get_activation(self, activation):
        if activation == "relu":
            return nn.ReLU()
        elif activation == "gelu":
            return nn.GELU()
        elif activation is None or activation == "linear":
            return nn.Identity()
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def forward(self, x):
        for conv, activation, pool in zip(self.layers, self.activations, self.poolings):
            x = activation(conv(x))
            if pool is not None:
                x = pool(x)
        return x


class FlexibleNormalizedScaleEmbedding(nn.Module):
    """
    Fully Configurable Waveform Embedding - NO HARDCODED DIMENSIONS

    Config example:
    ```json
    {
        "type": "normalized_scale",
        "normalization": "max_abs",  // or "std", "l2"
        "include_scale_feature": true,
        "eps": 1e-8,
        "conv2d_layers": [
            {"filters": 8, "kernel": [5, 1], "stride": [5, 1], "activation": "relu"},
            {"filters": 32, "kernel": [16, 3], "stride": [1, 3], "activation": "relu"}
        ],
        "conv1d_layers": [
            {"filters": 64, "kernel": 16, "activation": "relu", "maxpool": 2},
            {"filters": 128, "kernel": 16, "activation": "relu", "maxpool": 2},
            {"filters": 32, "kernel": 8, "activation": "relu", "maxpool": 2},
            {"filters": 32, "kernel": 8, "activation": "relu"},
            {"filters": 16, "kernel": 4, "activation": "relu"}
        ],
        "mlp": {
            "dims": [500, 500, 500],
            "activation": "relu"
        }
    }
    ```
    """

    def __init__(self, config, input_shape):
        super().__init__()

        self.input_shape = input_shape  # (time_samples, channels) e.g., (3000, 3)
        self.normalization = config.get("normalization", "max_abs")
        self.include_scale_feature = config.get("include_scale_feature", True)
        self.eps = config.get("eps", 1e-8)

        conv2d_config = {"layers": config.get("conv2d_layers", []), "input_channels": 1}
        self.conv2d_pipeline = FlexibleConv2DPipeline(conv2d_config, input_shape)

        conv2d_out_channels, conv2d_out_height, conv2d_out_width = (
            self.conv2d_pipeline.output_shape
        )

        conv1d_input_channels = conv2d_out_channels * conv2d_out_width
        conv1d_input_length = conv2d_out_height

        conv1d_config = {"layers": config.get("conv1d_layers", [])}
        self.conv1d_pipeline = FlexibleConv1DPipeline(
            conv1d_config, conv1d_input_channels, conv1d_input_length
        )

        flattened_features = self.conv1d_pipeline.output_features
        scale_features = 1 if self.include_scale_feature else 0
        mlp_input_dim = flattened_features + scale_features

        print(f"[FlexibleEmbedding] Auto-calculated dimensions:")
        print(f"  Conv2D output: {self.conv2d_pipeline.output_shape}")
        print(
            f"  Conv1D input: {conv1d_input_channels} channels, {conv1d_input_length} length"
        )
        print(
            f"  Conv1D output: {self.conv1d_pipeline.output_channels} channels, {self.conv1d_pipeline.output_length} length"
        )
        print(f"  Flattened features: {flattened_features}")
        print(f"  Scale features: {scale_features}")
        print(f"  MLP input dimension: {mlp_input_dim} (NO HARDCODING!)")

        mlp_config = config.get("mlp", {"dims": [500, 500, 500], "activation": "relu"})
        self.mlp = FlexibleMLP(mlp_input_dim, mlp_config)

        self.output_dim = self.mlp.output_dim

    def forward(self, x):
        """Forward pass with automatic dimension handling"""
        batch_size = x.shape[0]

        if self.normalization == "max_abs":
            max_abs = torch.max(torch.abs(x).view(batch_size, -1), dim=1, keepdim=True)[
                0
            ]
            max_abs = max_abs.view(batch_size, 1, 1) + self.eps
            x_normalized = x / max_abs

            if self.include_scale_feature:
                scale = (
                    torch.log(
                        torch.max(torch.abs(x).view(batch_size, -1), dim=1)[0]
                        + self.eps
                    )
                    / 100.0
                )
                scale = scale.view(batch_size, 1)
        elif self.normalization == "std":
            mean = x.mean(dim=(1, 2), keepdim=True)
            std = x.std(dim=(1, 2), keepdim=True) + self.eps
            x_normalized = (x - mean) / std
            scale = torch.log(std.view(batch_size, -1).mean(dim=1) + self.eps) / 100.0
            scale = scale.view(batch_size, 1)
        else:
            raise ValueError(f"Unknown normalization: {self.normalization}")

        x_normalized = x_normalized.unsqueeze(1)

        x_conv = self.conv2d_pipeline(x_normalized)

        batch, out_channels, height, width = x_conv.shape
        x_conv = x_conv.view(batch, out_channels * width, height)

        x_conv = self.conv1d_pipeline(x_conv)

        x_flat = x_conv.view(batch_size, -1)

        if self.include_scale_feature:
            x_with_scale = torch.cat([x_flat, scale], dim=1)
        else:
            x_with_scale = x_flat

        output = self.mlp(x_with_scale)

        return output


class DimensionCalculator:
    """
    Utility class to calculate dimensions through conv pipelines
    Useful for validation and debugging
    """

    @staticmethod
    def calculate_conv2d_output(input_shape, kernel, stride, padding):
        """Calculate output shape after Conv2D operation"""
        height_input, width_input = input_shape

        kernel_height, kernel_width = kernel

        stride_height, stride_width = stride

        padding_height, padding_width = padding

        height_output = (
            height_input + 2 * padding_height - kernel_height
        ) // stride_height + 1

        width_output = (
            width_input + 2 * padding_width - kernel_width
        ) // stride_width + 1

        return (height_output, width_output)

    @staticmethod
    def calculate_conv1d_output(input_length, kernel, stride, padding):
        """Calculate output length after Conv1D"""
        return (input_length + 2 * padding - kernel) // stride + 1

    @staticmethod
    def validate_architecture(config, input_shape):
        """
        Validate that a given config produces a valid architecture
        Returns (is_valid, message, final_dim)
        """
        try:
            current_shape = input_shape

            for layer in config.get("conv2d_layers", []):
                kernel = layer["kernel"]
                stride = layer.get("stride", [1, 1])
                padding = layer.get("padding", [0, 0])
                current_shape = DimensionCalculator.calculate_conv2d_output(
                    current_shape, kernel, stride, padding
                )

            conv2d_out_channels = (
                config["conv2d_layers"][-1]["filters"]
                if config.get("conv2d_layers")
                else 1
            )
            conv2d_out_width = current_shape[1]
            conv1d_channels = conv2d_out_channels * conv2d_out_width
            conv1d_length = current_shape[0]

            for layer in config.get("conv1d_layers", []):
                kernel = layer["kernel"]
                stride = layer.get("stride", 1)
                padding = layer.get("padding", 0)
                maxpool = layer.get("maxpool", None)

                conv1d_length = DimensionCalculator.calculate_conv1d_output(
                    conv1d_length, kernel, stride, padding
                )

                if maxpool:
                    conv1d_length = conv1d_length // maxpool

                conv1d_channels = layer["filters"]

            flattened = conv1d_channels * conv1d_length
            scale_feature = 1 if config.get("include_scale_feature", True) else 0
            final_dim = flattened + scale_feature

            if final_dim <= 0:
                return False, f"Invalid final dimension: {final_dim}", final_dim

            if conv1d_length <= 0:
                return False, f"Conv1D reduced length to {conv1d_length}", final_dim

            return True, f"Valid architecture. MLP input: {final_dim}", final_dim

        except Exception as e:
            return False, f"Error validating architecture: {str(e)}", None


__all__ = [
    "FlexibleMLP",
    "FlexibleConv2DPipeline",
    "FlexibleConv1DPipeline",
    "FlexibleNormalizedScaleEmbedding",
    "DimensionCalculator",
]
