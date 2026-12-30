"""Neural frequency heads and depth-attention refinement for S-parameter curves."""

from __future__ import annotations

import math

import torch
from torch import nn

from data import CHANNELS, INPUT_COLUMNS, fit_curve_scaling


class NeuralCurveModel(nn.Module):
    """Predict per-frequency dB offsets from the training-set mean."""

    def __init__(self, frequencies):
        super().__init__()
        n_frequencies = len(frequencies)
        n_inputs = len(INPUT_COLUMNS)
        self.backbone = nn.Sequential(
            nn.Linear(n_inputs, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
        )
        self.register_buffer("input_mean", torch.zeros(n_inputs))
        self.register_buffer("input_scale", torch.ones(n_inputs))
        self.register_buffer("curve_mean", torch.zeros(len(CHANNELS), n_frequencies))
        self.register_buffer("curve_scale", torch.ones(len(CHANNELS)))
        self.register_buffer("frequencies", torch.as_tensor(frequencies, dtype=torch.float32))
        self.s21_head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, n_frequencies))
        self.s11_head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, n_frequencies))

    def encode(self, geometries):
        return self.backbone((geometries - self.input_mean) / self.input_scale)

    @classmethod
    def from_training_data(cls, inputs, curves, frequencies):
        model = cls(frequencies)
        for name, values in fit_curve_scaling(inputs, curves).items():
            model.get_buffer(name).copy_(torch.as_tensor(values, dtype=torch.float32))
        return model

    def decode(self, features):
        offsets = torch.stack((self.s21_head(features), self.s11_head(features)), dim=1)
        return self.curve_mean + self.curve_scale[:, None] * offsets


class WindowLandmarkHead(nn.Module):
    """An independent MLP for each valley, conditioned on geometry and shared features."""

    def __init__(self, n_windows):
        super().__init__()
        self.windows = nn.ModuleList(
            nn.Sequential(nn.Linear(64 + len(INPUT_COLUMNS), 32), nn.SiLU(), nn.Linear(32, 14))
            for _ in range(n_windows)
        )

    def forward(self, geometry, features):
        inputs = torch.cat((geometry, features), dim=-1)
        return torch.stack([head(inputs) for head in self.windows], dim=1)


class ValleyDepthAttention(nn.Module):
    """Use six geometry tokens, a context token, and one query token per valley."""

    def __init__(self, n_windows):
        super().__init__()
        width = 32
        n_inputs = len(INPUT_COLUMNS)
        self.geometry_weight = nn.Parameter(torch.empty(n_inputs, width))
        self.geometry_bias = nn.Parameter(torch.empty(n_inputs, width))
        self.queries = nn.Parameter(torch.empty(n_windows, width))
        for parameter in (self.geometry_weight, self.geometry_bias, self.queries):
            nn.init.normal_(parameter, std=0.15)
        self.context = nn.Linear(64, width)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=64, dropout=0.05,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        nn.init.normal_(self.readout[-1].weight, std=0.02)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, geometry, features):
        geometry_tokens = geometry.unsqueeze(-1) * self.geometry_weight + self.geometry_bias
        context = self.context(features).unsqueeze(1)
        queries = self.queries.unsqueeze(0).expand(len(geometry), -1, -1)
        encoded = self.encoder(torch.cat((geometry_tokens, context, queries), dim=1))
        return self.readout(encoded[:, -self.queries.shape[0]:])


class DepthAttentionLandmarkHead(nn.Module):
    """Predict window parameters with MLPs and add an attention correction to depth."""

    def __init__(self, n_windows):
        super().__init__()
        self.windows = WindowLandmarkHead(n_windows)
        self.depth_attention = ValleyDepthAttention(n_windows)

    def forward(self, geometry, features):
        parameters = self.windows(geometry, features)
        depth = parameters[..., 1:2] + self.depth_attention(geometry, features)
        return torch.cat((parameters[..., :1], depth, parameters[..., 2:]), dim=-1)


class ValleyLandmarkModel(nn.Module):
    """Refine S11 windows while preserving the neural baseline endpoints."""

    def __init__(self, baseline, frequencies, windows):
        super().__init__()
        self.baseline = baseline
        self.windows = tuple(windows)
        n_windows = len(self.windows)
        self.register_buffer("frequencies", torch.as_tensor(frequencies, dtype=torch.float32))
        self.register_buffer("center_ref", torch.zeros(n_windows))
        self.register_buffer("center_scale", torch.ones(n_windows))
        self.register_buffer("depth_ref", torch.zeros(n_windows))
        self.register_buffer("knots", torch.tensor([0., .001, .008, .031, .125, .40, 1.]))
        self.landmarks = DepthAttentionLandmarkHead(n_windows)

    def forward(self, inputs):
        curves, _, _ = self.predict_with_landmarks(inputs)
        return curves

    def predict_with_landmarks(self, inputs):
        features = self.baseline.encode(inputs)
        base = self.baseline.decode(features)
        return self.refine_windows(inputs, features, base)

    def refine_windows(self, inputs, features, base):
        geometry = (inputs - self.baseline.input_mean) / self.baseline.input_scale
        parameters = self.landmarks(geometry, features)
        s11 = base[:, 1].clone()
        centers, depths = [], []
        for index, window in enumerate(self.windows):
            frequencies = self.frequencies[window]
            params = parameters[:, index]
            center = self.center_ref[index] + self.center_scale[index] * params[:, 0]
            center = center.clamp(frequencies[1], frequencies[-2])
            left_db, right_db = base[:, 1, window.start], base[:, 1, window.stop - 1]
            bottom_db = self.depth_ref[index] + 8 * params[:, 1]
            bottom_db = torch.minimum(bottom_db, torch.minimum(left_db, right_db) - 0.1)

            on_left = frequencies[None, :] <= center[:, None]
            extent = torch.where(on_left, center[:, None] - frequencies[0], frequencies[-1] - center[:, None])
            distance = ((frequencies[None, :] - center[:, None]) / extent).square()
            side_weights = params[:, 2:].reshape(-1, 2, 6).softmax(dim=-1)
            weights = torch.where(on_left[..., None], side_weights[:, 0, None], side_weights[:, 1, None])
            # Nonnegative ramp weights keep power monotone on each side.
            basis = ((distance[..., None] - self.knots[:-1]) / self.knots.diff()).clamp(0, 1)
            growth = (basis * weights).sum(dim=-1)
            edge_db = torch.where(on_left, left_db[:, None], right_db[:, None])
            bottom_power = torch.exp((math.log(10) / 10) * bottom_db[:, None])
            edge_power = torch.exp((math.log(10) / 10) * edge_db)
            power = bottom_power + (edge_power - bottom_power) * growth
            profile = 10 * power.clamp_min(1e-12).log10()
            # Use the matching endpoint values exactly on the sampled grid.
            profile = torch.cat((left_db[:, None], profile[:, 1:-1], right_db[:, None]), dim=1)
            s11[:, window] = profile
            centers.append(center)
            depths.append(profile.amin(dim=1))

        return torch.stack((base[:, 0], s11), dim=1), torch.stack(centers, dim=1), torch.stack(depths, dim=1)


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this PyTorch environment.")
    return device


def load_curve_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 6 or checkpoint.get("curve_model") != "neural-refine":
        raise ValueError("Expected a neural-refine checkpoint. Use the original branch for other models.")
    frequencies = checkpoint["frequencies_ghz"].numpy()
    if checkpoint["neural_points"] != len(frequencies):
        raise ValueError("Expected a checkpoint trained with a readout at every frequency.")
    windows = tuple(slice(start, stop) for start, stop in checkpoint["landmark_windows"])
    baseline = NeuralCurveModel(frequencies)
    model = ValleyLandmarkModel(baseline, frequencies, windows)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), frequencies


@torch.inference_mode()
def predict_curves(model, geometries, batch_size=128):
    predictions = []
    device = next(model.parameters()).device
    for start in range(0, len(geometries), batch_size):
        batch = torch.as_tensor(
            geometries[start:start + batch_size], dtype=torch.float32, device=device,
        )
        predictions.append(model(batch).cpu())
    return torch.cat(predictions).numpy()
