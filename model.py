"""PCA and landmark decoders for S-parameter curves."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from data import CHANNELS, INPUT_COLUMNS, fit_curve_scaling, fit_preprocessing


def project_single_valley(curves):
    # Raise secondary dips to preserve monotonicity on each side of the interior minimum.
    positions = torch.arange(curves.shape[-1], device=curves.device)
    center = curves[:, 1:-1].argmin(dim=1, keepdim=True) + 1
    on_left = positions <= center
    left = curves.masked_fill(~on_left, -torch.inf)
    left = left.flip((-1,)).cummax(dim=1).values.flip((-1,))
    right = curves.masked_fill(positions < center, -torch.inf).cummax(dim=1).values
    return torch.where(on_left, left, right)


class CurveBackbone(nn.Module):
    def __init__(self, n_frequencies):
        super().__init__()
        n_inputs = len(INPUT_COLUMNS)
        self.backbone = nn.Sequential(
            nn.Linear(n_inputs, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
        )
        self.register_buffer("input_mean", torch.zeros(n_inputs))
        self.register_buffer("input_scale", torch.ones(n_inputs))
        self.register_buffer("curve_mean", torch.zeros(len(CHANNELS), n_frequencies))
        self.register_buffer("curve_scale", torch.ones(len(CHANNELS)))

    def encode(self, geometries):
        return self.backbone((geometries - self.input_mean) / self.input_scale)

    def forward(self, geometries):
        return self.decode(self.encode(geometries))


class CurveModel(CurveBackbone):
    def __init__(self, n_frequencies: int, ranks: tuple[int, int], *, s11_valley_windows=()):
        super().__init__(n_frequencies)
        self.s11_valley_windows = tuple(s11_valley_windows)
        self.s21_head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, ranks[0]))
        self.s11_head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, ranks[1]))

        self.register_buffer("s21_decoder", torch.zeros(ranks[0], n_frequencies))
        self.register_buffer("s11_decoder", torch.zeros(ranks[1], n_frequencies))

    @classmethod
    def from_training_data(cls, inputs, curves, ranks, *, s11_valley_windows=()):
        model = cls(curves.shape[-1], ranks, s11_valley_windows=s11_valley_windows)
        for name, values in fit_preprocessing(inputs, curves, ranks).items():
            model.get_buffer(name).copy_(torch.as_tensor(values, dtype=torch.float32))
        return model

    def decode(self, features):
        return self.decode_coefficients(self.s21_head(features), self.s11_head(features))

    def decode_coefficients(self, s21_coefficients, s11_coefficients):
        s21 = s21_coefficients @ self.s21_decoder
        s11 = s11_coefficients @ self.s11_decoder
        curves = torch.stack((s21, s11), dim=1) + self.curve_mean
        if not self.s11_valley_windows:
            return curves

        s11 = curves[:, 1].clone()
        for window in self.s11_valley_windows:
            s11[:, window] = project_single_valley(curves[:, 1, window])
        return torch.stack((curves[:, 0], s11), dim=1)


class NeuralCurveModel(CurveBackbone):
    """Predict dB offsets from the mean curve with two neural readouts."""

    def __init__(self, frequencies, points):
        super().__init__(len(frequencies))
        self.points = points
        self.register_buffer("frequencies", torch.as_tensor(frequencies, dtype=torch.float32))
        self.s21_head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, points))
        self.s11_head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, points))

    @classmethod
    def from_training_data(cls, inputs, curves, frequencies, points):
        model = cls(frequencies, points)
        for name, values in fit_curve_scaling(inputs, curves).items():
            model.get_buffer(name).copy_(torch.as_tensor(values, dtype=torch.float32))
        return model

    def decode(self, features):
        offsets = torch.stack((self.s21_head(features), self.s11_head(features)), dim=1)
        if self.points != len(self.frequencies):
            offsets = F.interpolate(offsets, size=len(self.frequencies), mode="linear", align_corners=True)
        return self.curve_mean + self.curve_scale[:, None] * offsets


class WindowLandmarkHead(nn.Module):
    """An independent MLP for each valley, conditioned on the geometry and frozen features."""

    def __init__(self, n_windows):
        super().__init__()
        self.windows = nn.ModuleList(
            nn.Sequential(nn.Linear(64 + len(INPUT_COLUMNS), 32), nn.SiLU(), nn.Linear(32, 14))
            for _ in range(n_windows)
        )

    def forward(self, geometry, features):
        inputs = torch.cat((geometry, features), dim=-1)
        return torch.stack([head(inputs) for head in self.windows], dim=1)


class AttentionLandmarkHead(nn.Module):
    """Use six geometry tokens, a context token, and one query token per valley."""

    def __init__(self, n_windows, output_size=14):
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
        self.readout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, output_size))
        nn.init.normal_(self.readout[-1].weight, std=0.02)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, geometry, features):
        geometry_tokens = geometry.unsqueeze(-1) * self.geometry_weight + self.geometry_bias
        context = self.context(features).unsqueeze(1)
        queries = self.queries.unsqueeze(0).expand(len(geometry), -1, -1)
        encoded = self.encoder(torch.cat((geometry_tokens, context, queries), dim=1))
        return self.readout(encoded[:, -self.queries.shape[0]:])


class DepthResidualLandmarkHead(nn.Module):
    """Use window MLPs for shape and position, with a dedicated depth correction."""

    def __init__(self, n_windows, *, use_attention):
        super().__init__()
        self.windows = WindowLandmarkHead(n_windows)
        if use_attention:
            self.depth_attention = AttentionLandmarkHead(n_windows, output_size=1)
        else:
            self.depth_attention = None
            self.depth_mlp = nn.Sequential(
                nn.Linear(64 + len(INPUT_COLUMNS), 150), nn.SiLU(), nn.Linear(150, n_windows)
            )
            nn.init.normal_(self.depth_mlp[-1].weight, std=0.02)
            nn.init.zeros_(self.depth_mlp[-1].bias)

    def forward(self, geometry, features):
        parameters = self.windows(geometry, features)
        if self.depth_attention is not None:
            correction = self.depth_attention(geometry, features)
        else:
            correction = self.depth_mlp(torch.cat((geometry, features), dim=-1)).unsqueeze(-1)
        depth = parameters[..., 1:2] + correction
        return torch.cat((parameters[..., :1], depth, parameters[..., 2:]), dim=-1)


class PCAAttentionModel(nn.Module):
    """Fuse S11 baseline coefficients and attention features before a fixed PCA decode."""

    def __init__(self, baseline, frequencies, windows, *, freeze_baseline=True):
        super().__init__()
        self.baseline = baseline
        if freeze_baseline:
            self.baseline.requires_grad_(False).eval()
        self.register_buffer("frequencies", torch.as_tensor(frequencies, dtype=torch.float32))
        rank = baseline.s11_decoder.shape[0]
        token_output = 8
        self.attention = AttentionLandmarkHead(len(windows), output_size=token_output)
        self.fusion = nn.Sequential(
            nn.Linear(rank + len(windows) * token_output, 128), nn.SiLU(), nn.Linear(128, rank)
        )

    def predict_with_baseline(self, inputs):
        geometry = (inputs - self.baseline.input_mean) / self.baseline.input_scale
        features = self.baseline.backbone(geometry)
        s21_coefficients = self.baseline.s21_head(features)
        s11_coefficients = self.baseline.s11_head(features)
        base = self.baseline.decode_coefficients(s21_coefficients, s11_coefficients)
        attention_features = self.attention(geometry, features).flatten(1)
        fused_coefficients = self.fusion(torch.cat((s11_coefficients, attention_features), dim=1))
        s11 = fused_coefficients @ self.baseline.s11_decoder + self.baseline.curve_mean[1]
        return torch.stack((base[:, 0], s11), dim=1), base, fused_coefficients

    def forward(self, inputs):
        curves, _, _ = self.predict_with_baseline(inputs)
        return curves


class ValleyLandmarkModel(nn.Module):
    """Replace eligible S11 windows with monotone profiles anchored to the PCA model."""

    def __init__(self, baseline, frequencies, windows, *, head_type="mlp", freeze_baseline=True,
                 learned_powers=False):
        super().__init__()
        self.baseline = baseline
        if freeze_baseline:
            self.baseline.requires_grad_(False).eval()
        self.windows = tuple(windows)
        self.head_type = head_type
        n_windows = len(self.windows)
        self.register_buffer("frequencies", torch.as_tensor(frequencies, dtype=torch.float32))
        self.register_buffer("center_ref", torch.zeros(n_windows))
        self.register_buffer("center_scale", torch.ones(n_windows))
        self.register_buffer("depth_ref", torch.zeros(n_windows))
        self.register_buffer("knots", torch.tensor([0., .001, .008, .031, .125, .40, 1.]))
        if learned_powers:
            exponents = torch.tensor([.65, .8, 1., 1.25, 1.65, 2.4])
            self.log_powers = nn.Parameter(exponents.log().repeat(n_windows, 2, 1))
        else:
            self.register_parameter("log_powers", None)
        if head_type == "mlp":
            self.landmarks = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, n_windows * 14))
        elif head_type == "shared-linear":
            self.landmarks = nn.Linear(64, n_windows * 14)
        elif head_type == "window-mlp":
            self.landmarks = WindowLandmarkHead(n_windows)
        elif head_type == "attention":
            self.landmarks = AttentionLandmarkHead(n_windows)
        elif head_type in {"depth-attention", "depth-mlp"}:
            self.landmarks = DepthResidualLandmarkHead(n_windows, use_attention=head_type == "depth-attention")
        else:
            raise ValueError(f"Unknown landmark head: {head_type}.")

    def forward(self, inputs):
        curves, _, _ = self.predict_with_landmarks(inputs)
        return curves

    def predict_with_landmarks(self, inputs):
        features = self.baseline.encode(inputs)
        base = self.baseline.decode(features)
        return self.refine_windows(inputs, features, base)

    def refine_windows(self, inputs, features, base):
        if self.head_type in {"mlp", "shared-linear"}:
            parameters = self.landmarks(features).reshape(-1, len(self.windows), 14)
        else:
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
            if self.log_powers is None:
                basis = ((distance[..., None] - self.knots[:-1]) / self.knots.diff()).clamp(0, 1)
            else:
                exponents = self.log_powers[index].exp()
                powers = torch.where(on_left[..., None], exponents[0], exponents[1])
                # Positive exponents and mixture weights preserve monotonicity.
                basis = distance[..., None].clamp_min(1e-12).pow(powers)
                basis = basis.masked_fill(distance[..., None] == 0, 0)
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
    version = checkpoint.get("format_version")
    if version not in (1, 2, 3, 4, 5, 6):
        raise ValueError("Unsupported checkpoint format.")
    frequencies = checkpoint["frequencies_ghz"].numpy()
    windows = tuple(slice(start, stop) for start, stop in checkpoint.get("s11_valley_windows", ())) if version >= 2 else ()
    if version == 6:
        model = NeuralCurveModel(frequencies, checkpoint["neural_points"])
        curve_mode = checkpoint["curve_model"]
        if curve_mode != "neural-direct":
            landmark_windows = tuple(slice(start, stop) for start, stop in checkpoint["landmark_windows"])
            model = ValleyLandmarkModel(model, frequencies, landmark_windows, head_type="depth-attention",
                                       learned_powers=curve_mode == "neural-power")
        model.load_state_dict(checkpoint["model_state"])
        return model.to(device).eval(), frequencies

    model = CurveModel(len(frequencies), tuple(checkpoint["ranks"]), s11_valley_windows=windows)
    if version == 5:
        landmark_windows = tuple(slice(start, stop) for start, stop in checkpoint["landmark_windows"])
        model = PCAAttentionModel(model, frequencies, landmark_windows)
    elif version in (3, 4):
        landmark_windows = tuple(slice(start, stop) for start, stop in checkpoint["landmark_windows"])
        head_type = checkpoint["landmark_head"] if version == 4 else "mlp"
        model = ValleyLandmarkModel(model, frequencies, landmark_windows, head_type=head_type)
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
