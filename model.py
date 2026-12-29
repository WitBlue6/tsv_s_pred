"""The shared MLP and two fixed PCA decoders."""

from __future__ import annotations

import torch
from torch import nn

from data import CHANNELS, INPUT_COLUMNS, fit_preprocessing


class CurveModel(nn.Module):
    def __init__(self, n_frequencies: int, ranks: tuple[int, int]):
        super().__init__()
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
    def from_training_data(cls, inputs, curves, ranks):
        model = cls(curves.shape[-1], ranks)
        for name, values in fit_preprocessing(inputs, curves, ranks).items():
            model.get_buffer(name).copy_(torch.as_tensor(values, dtype=torch.float32))
        return model

    def forward(self, geometries):
        features = self.backbone((geometries - self.input_mean) / self.input_scale)
        s21 = self.s21_head(features) @ self.s21_decoder
        s11 = self.s11_head(features) @ self.s11_decoder
        return torch.stack((s21, s11), dim=1) + self.curve_mean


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
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format.")
    frequencies = checkpoint["frequencies_ghz"].numpy()
    model = CurveModel(len(frequencies), tuple(checkpoint["ranks"]))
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
