"""The shared MLP and two fixed PCA decoders."""

from __future__ import annotations

import torch
from torch import nn

from data import CHANNELS, INPUT_COLUMNS, fit_preprocessing


def project_single_valley(curves):
    # Raise secondary dips to preserve monotonicity on each side of the interior minimum.
    positions = torch.arange(curves.shape[-1], device=curves.device)
    center = curves[:, 1:-1].argmin(dim=1, keepdim=True) + 1
    on_left = positions <= center
    left = curves.masked_fill(~on_left, -torch.inf)
    left = left.flip((-1,)).cummax(dim=1).values.flip((-1,))
    right = curves.masked_fill(positions < center, -torch.inf).cummax(dim=1).values
    return torch.where(on_left, left, right)


class CurveModel(nn.Module):
    def __init__(self, n_frequencies: int, ranks: tuple[int, int], *, s11_valley_windows=()):
        super().__init__()
        self.s11_valley_windows = tuple(s11_valley_windows)
        n_inputs = len(INPUT_COLUMNS)
        self.backbone = nn.Sequential(
            nn.Linear(n_inputs, 64), nn.SiLU(),
            nn.Linear(64, 64), nn.SiLU(),
        )
        self.s21_head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, ranks[0]))
        self.s11_head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, ranks[1]))

        self.register_buffer("input_mean", torch.zeros(n_inputs))
        self.register_buffer("input_scale", torch.ones(n_inputs))
        self.register_buffer("curve_mean", torch.zeros(len(CHANNELS), n_frequencies))
        self.register_buffer("curve_scale", torch.ones(len(CHANNELS)))
        self.register_buffer("s21_decoder", torch.zeros(ranks[0], n_frequencies))
        self.register_buffer("s11_decoder", torch.zeros(ranks[1], n_frequencies))

    @classmethod
    def from_training_data(cls, inputs, curves, ranks, *, s11_valley_windows=()):
        model = cls(curves.shape[-1], ranks, s11_valley_windows=s11_valley_windows)
        for name, values in fit_preprocessing(inputs, curves, ranks).items():
            model.get_buffer(name).copy_(torch.as_tensor(values, dtype=torch.float32))
        return model

    def forward(self, geometries):
        features = self.backbone((geometries - self.input_mean) / self.input_scale)
        s21 = self.s21_head(features) @ self.s21_decoder
        s11 = self.s11_head(features) @ self.s11_decoder
        curves = torch.stack((s21, s11), dim=1) + self.curve_mean
        if not self.s11_valley_windows:
            return curves

        s11 = curves[:, 1].clone()
        for window in self.s11_valley_windows:
            s11[:, window] = project_single_valley(curves[:, 1, window])
        return torch.stack((curves[:, 0], s11), dim=1)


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
    if version not in (1, 2):
        raise ValueError("Unsupported checkpoint format.")
    frequencies = checkpoint["frequencies_ghz"].numpy()
    windows = tuple(slice(start, stop) for start, stop in checkpoint["s11_valley_windows"]) if version == 2 else ()
    model = CurveModel(len(frequencies), tuple(checkpoint["ranks"]), s11_valley_windows=windows)
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), frequencies


@torch.inference_mode()
def predict_curves(model, geometries, batch_size=128):
    predictions = []
    for start in range(0, len(geometries), batch_size):
        batch = torch.as_tensor(
            geometries[start:start + batch_size], dtype=torch.float32, device=model.input_mean.device,
        )
        predictions.append(model(batch).cpu())
    return torch.cat(predictions).numpy()
