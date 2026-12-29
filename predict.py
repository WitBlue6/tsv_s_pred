"""Predict both dB curves for geometries in a CSV."""

import argparse
from pathlib import Path

from data import read_geometries, write_predictions
from model import load_curve_model, predict_curves, resolve_device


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
        model, frequencies = load_curve_model(args.checkpoint, device)
        predictions = predict_curves(model, geometries, args.batch_size)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_predictions(
            args.output, [(args.input.stem, sample_id) for sample_id in ids],
            geometries, frequencies, predictions,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")
    print(f"{len(ids)} geometries × {len(frequencies)} frequencies saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
