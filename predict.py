"""Predict both dB curves for geometries in a CSV."""

import argparse
from pathlib import Path

import numpy as np
import torch

from data import read_geometries, write_predictions
from model import CurveModel, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="auto, cpu, cuda, cuda:N, or mps")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")

    try:
        ids, geometries = read_geometries(args.input)
        device = resolve_device(args.device)
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if checkpoint.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format.")
        frequencies = checkpoint["frequencies_ghz"].numpy()
        model = CurveModel(len(frequencies), tuple(checkpoint["ranks"]))
        model.load_state_dict(checkpoint["model_state"])
        model.to(device).eval()

        predictions = []
        with torch.inference_mode():
            for start in range(0, len(geometries), args.batch_size):
                batch = torch.as_tensor(
                    geometries[start:start + args.batch_size], dtype=torch.float32, device=device,
                )
                predictions.append(model(batch).cpu().numpy())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_predictions(
            args.output, [(args.input.stem, sample_id) for sample_id in ids],
            geometries, frequencies, np.concatenate(predictions),
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
    print(f"{len(ids)} geometries × {len(frequencies)} frequencies saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
