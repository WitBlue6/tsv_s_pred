"""Train the S21/S11 network and evaluate the selected checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import math
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import load_dataset, split_dataset, write_predictions
from metrics import curve_metrics, frequency_weights, valley_slices
from model import CurveModel, resolve_device


def write_split(path, dataset, splits):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "batch", "ID"))
        for name, indices in splits.items():
            writer.writerows((name, *dataset.keys[index]) for index in indices)


def weighted_loss(predicted, measured, scales, weights, *, s11_local_weight=0.0, s11_windows=()):
    error = (predicted - measured) / scales[None, :, None]
    point_loss = F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.5, reduction="none")
    curve_loss = (point_loss * weights).mean()
    if s11_local_weight == 0:
        return curve_loss

    neighbors = torch.arange(-1, 2, device=predicted.device)
    local_terms = []
    for window in s11_windows:
        center = measured[:, 1, window].argmin(dim=1, keepdim=True)
        indices = (center + neighbors).clamp(0, window.stop - window.start - 1)
        local_terms.append(point_loss[:, 1, window].gather(1, indices))
    local_weights = point_loss.new_tensor((0.25, 0.5, 0.25))
    local_loss = (torch.stack(local_terms, dim=1) * local_weights).sum(dim=-1).mean()
    return curve_loss + s11_local_weight * local_loss


def single_valley_windows(s11_curves, windows):
    eligible = []
    for window in windows:
        band = s11_curves[:, window]
        bottom = band.argmin(axis=1)
        slopes = np.diff(band, axis=1)
        on_left = np.arange(slopes.shape[1]) < bottom[:, None]
        interior = (bottom > 0) & (bottom < band.shape[1] - 1)
        if interior.all() and np.where(on_left, slopes <= 0, slopes >= 0).all():
            eligible.append(window)
    return tuple(eligible)


def train_epoch(model, inputs, targets, batch_size, weights, optimizer, *, loss_fn=weighted_loss):
    model.train()
    order = torch.randperm(len(inputs), device=inputs.device)
    total_loss = torch.zeros((), device=inputs.device)
    for indices in order.split(batch_size):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(inputs[indices]), targets[indices], model.curve_scale, weights)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(indices)
    return (total_loss / len(inputs)).item()


def save_checkpoint(path, model, frequencies, ranks, epoch):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "format_version": 2 if model.s11_valley_windows else 1,
        "s11_valley_windows": [[window.start, window.stop] for window in model.s11_valley_windows],
        "ranks": list(ranks),
        "frequencies_ghz": torch.from_numpy(frequencies),
        "model_state": model.state_dict(),
        "epoch": epoch,
    }, temporary)
    temporary.replace(path)


def run_training(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    dataset = load_dataset(args.data_dir)
    splits = split_dataset(dataset, args.val_size, args.test_size, args.seed)
    train_rows = splits["train"]
    loss_fn = weighted_loss
    constrained_windows = ()
    if args.s11_local_weight > 0:
        windows = tuple(window for _, _, window in valley_slices(dataset.frequencies, "S11"))
        if not windows:
            raise ValueError("S11 local loss requires a complete S11 valley window with at least three frequencies.")
        loss_fn = partial(weighted_loss, s11_local_weight=args.s11_local_weight, s11_windows=windows)
        constrained_windows = single_valley_windows(dataset.curves[train_rows, 1], windows)

    ranks = (args.s21_components, args.s11_components)
    model = CurveModel.from_training_data(
        dataset.inputs[train_rows], dataset.curves[train_rows], ranks, s11_valley_windows=constrained_windows,
    )
    model.to(device)

    inputs = {
        name: torch.as_tensor(dataset.inputs[indices], dtype=torch.float32, device=device)
        for name, indices in splits.items()
    }
    targets = {
        name: torch.as_tensor(dataset.curves[indices], dtype=torch.float32, device=device)
        for name, indices in splits.items()
        if name != "test"
    }
    weights = torch.from_numpy(frequency_weights(dataset.frequencies)).to(device)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    write_split(args.out_dir / "split.csv", dataset, splits)
    counts = {name: len(indices) for name, indices in splits.items()}
    print(f"Device {device} | {len(dataset.frequencies)} frequencies | {dataset.duplicates} duplicate rows removed")
    print(f"Split {counts} | S21/S11 PCA ranks {ranks}", flush=True)
    if args.s11_local_weight > 0:
        print(f"S11 local loss weight {args.s11_local_weight:g} across {len(windows)} windows | "
              f"single-valley constraint in {len(constrained_windows)} windows", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.05)
    best_loss, best_epoch = math.inf, 0
    checkpoint_path = args.out_dir / "best.pt"
    with (args.out_dir / "history.csv").open("x", encoding="utf-8", newline="") as stream:
        history = csv.writer(stream)
        history.writerow(("epoch", "train_loss", "validation_loss", "learning_rate"))
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(
                model, inputs["train"], targets["train"], args.batch_size, weights, optimizer, loss_fn=loss_fn,
            )
            model.eval()
            with torch.inference_mode():
                predicted = model(inputs["validation"])
                val_loss = loss_fn(predicted, targets["validation"], model.curve_scale, weights).item()
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise ValueError(f"Nonfinite loss at epoch {epoch}.")
            history.writerow((epoch, train_loss, val_loss, optimizer.param_groups[0]["lr"]))
            stream.flush()
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                save_checkpoint(checkpoint_path, model, dataset.frequencies, ranks, epoch)
            if epoch == 1 or epoch % 25 == 0:
                print(f"Epoch {epoch:4d} | train {train_loss:.6f} | validation {val_loss:.6f}", flush=True)
            if epoch - best_epoch >= args.patience:
                print(f"Early stopping at epoch {epoch}.", flush=True)
                break
            schedule.step()

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    report = {
        "arguments": {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()},
        "device": str(device),
        "num_frequencies": len(dataset.frequencies),
        "split_sizes": counts,
        "duplicates_removed": dataset.duplicates,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
    }
    with torch.inference_mode():
        for name in ("validation", "test"):
            indices = splits[name]
            measured = dataset.curves[indices]
            predictions = model(inputs[name]).cpu().numpy()
            report[name] = curve_metrics(dataset.frequencies, predictions, measured)
            if name == "test":
                write_predictions(
                    args.out_dir / "test_predictions.csv",
                    [dataset.keys[index] for index in indices],
                    dataset.inputs[indices], dataset.frequencies, predictions, measured,
                )

    with (args.out_dir / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Best epoch {best_epoch}; test MAE: "
          f"S21 {report['test']['S21']['mae_db']:.4f} dB, "
          f"S11 {report['test']['S11']['mae_db']:.4f} dB")
    print(f"Results: {args.out_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("datas"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/baseline"))
    parser.add_argument("--val-size", type=int, default=50)
    parser.add_argument("--test-size", type=int, default=50)
    parser.add_argument("--s21-components", type=int, default=8)
    parser.add_argument("--s11-components", type=int, default=48)
    parser.add_argument(
        "--s11-local-weight", "--s11-depth-weight", dest="s11_local_weight", type=float, default=0.02,
        help="Weight for S11 loss near the measured valleys (default: 0.02, 0 disables local loss and constraint)",
    )
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N, or mps")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        parser.error("epochs, patience, batch size, and threads must be positive.")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.seed < 0:
        parser.error("Learning rate must be finite and positive, and the seed must be nonnegative.")
    if not math.isfinite(args.s11_local_weight) or args.s11_local_weight < 0:
        parser.error("S11 local loss weight must be finite and nonnegative.")
    try:
        run_training(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
