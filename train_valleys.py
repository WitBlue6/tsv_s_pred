"""Train an S11 landmark decoder jointly or on a frozen PCA checkpoint."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import load_dataset, split_dataset, write_predictions
from metrics import VALLEY_TOLERANCES, curve_metrics, frequency_weights, valley_slices
from model import CurveModel, NeuralCurveModel, PCAAttentionModel, ValleyLandmarkModel
from model import load_curve_model, predict_curves, resolve_device
from train import single_valley_windows, weighted_loss, write_split


def read_splits(path, dataset):
    positions = {key: index for index, key in enumerate(dataset.keys)}
    splits = {"train": [], "validation": [], "test": []}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"split", "batch", "ID"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected split, batch, and ID columns.")
        for row in reader:
            key = (row["batch"], row["ID"])
            if row["split"] not in splits or key in seen or key not in positions:
                raise ValueError(f"{path}: invalid or unmatched split entry {key}. Use the original data directory.")
            seen.add(key)
            splits[row["split"]].append(positions[key])
    if seen != set(positions) or any(not indices for indices in splits.values()):
        raise ValueError("The baseline split must cover the original data with nonempty train, validation, and test sets.")
    return {name: np.asarray(indices, dtype=np.int64) for name, indices in splits.items()}


def landmark_targets(frequencies, s11, windows):
    minima = np.stack([s11[:, window].argmin(axis=1) + window.start for window in windows], axis=1)
    rows = np.arange(len(s11))[:, None]
    depths = s11[rows, minima]
    power = 10 ** (s11 / 10)
    left = np.maximum(minima - 1, 0)
    right = np.minimum(minima + 1, len(frequencies) - 1)
    left_step = frequencies[minima] - frequencies[left]
    right_step = frequencies[right] - frequencies[minima]
    left_slope = np.divide(power[rows, minima] - power[rows, left], left_step,
                           out=np.zeros_like(depths), where=left_step > 0)
    right_slope = np.divide(power[rows, right] - power[rows, minima], right_step,
                            out=np.zeros_like(depths), where=right_step > 0)
    slope_delta = right_slope - left_slope
    gradient = right_step * left_slope + left_step * right_slope
    correction = np.divide(gradient, 2 * slope_delta, out=np.zeros_like(depths),
                           where=(slope_delta > 0) & (left_step > 0) & (right_step > 0))
    centers = frequencies[minima] - np.clip(correction, -right_step, left_step)
    return minima, centers, depths


def validation_score(predicted, target, frequencies, indices, depths, windows, priority):
    terms = []
    for index in priority:
        window = windows[index]
        estimate, local_index = predicted[:, 1, window].min(dim=1)
        frequency_error = (frequencies[local_index + window.start] - frequencies[indices[:, index]]).abs()
        depth_error = (estimate - depths[:, index]).abs()
        terms.append(frequency_error.mean() / 0.1 + depth_error.mean() / 3)
    full_mae = (predicted[:, 1] - target[:, 1]).abs().mean()
    return (torch.stack(terms).mean() + 0.25 * full_mae / 0.15).item()


def auxiliary_valley_loss(kind, predicted, depth_error, acceptable_frequencies, windows):
    if kind == "tail":
        per_case = F.smooth_l1_loss(depth_error, torch.zeros_like(depth_error), beta=0.5, reduction="none")
        tail_count = max(1, math.ceil(len(per_case) / 4))
        return 0.02 * per_case.topk(tail_count, dim=0).values.mean()

    frequency_mass = []
    for index, window in enumerate(windows):
        logits = -predicted[:, 1, window] / 1.2
        accepted = logits.masked_fill(~acceptable_frequencies[:, index, window], -torch.inf)
        frequency_mass.append((accepted.logsumexp(dim=1) - logits.logsumexp(dim=1)).exp())
    depth_pass = ((VALLEY_TOLERANCES[1] - (depth_error * 3).abs()) / 0.6).sigmoid()
    return 0.04 * (1 - depth_pass * torch.stack(frequency_mass, dim=1)).mean()


def sampled_valley_predictions(s11, frequencies, windows):
    centers, depths = [], []
    for window in windows:
        band = s11[:, window]
        probability = (-band).softmax(dim=1)  # 1 dB soft-min temperature
        centers.append((probability * frequencies[window]).sum(dim=1))
        depths.append(band.amin(dim=1))
    return torch.stack(centers, dim=1), torch.stack(depths, dim=1)


def wrong_slope_loss(s11, frequencies, windows, target_centers):
    violations = []
    for index, window in enumerate(windows):
        band = frequencies[window]
        midpoints = (band[:-1] + band[1:]) * 0.5
        offset = midpoints - target_centers[:, index, None]
        outside_center = offset.abs() > VALLEY_TOLERANCES[0]
        slopes = s11[:, window].diff(dim=1)
        wrong_direction = (-offset.sign() * slopes).relu()
        error = wrong_direction * outside_center / 0.5
        violations.append(F.smooth_l1_loss(error, torch.zeros_like(error), beta=0.5))
    return torch.stack(violations).mean()


def run_training(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    dataset = load_dataset(args.data_dir)
    frequencies = dataset.frequencies
    neural = args.curve_model != "pca"
    direct_neural = args.curve_model == "neural-direct"
    if args.from_scratch:
        splits = (read_splits(args.split_file, dataset) if args.split_file is not None
                  else split_dataset(dataset, args.val_size, args.test_size, args.seed))
        train_rows = splits["train"]
        train_inputs, train_curves = dataset.inputs[train_rows], dataset.curves[train_rows]
        if neural:
            points = args.neural_points or len(frequencies)
            if points > len(frequencies):
                raise ValueError("--neural-points cannot exceed the number of frequencies.")
            baseline = NeuralCurveModel.from_training_data(train_inputs, train_curves, frequencies, points)
        else:
            baseline = CurveModel.from_training_data(train_inputs, train_curves,
                                                     (args.s21_components, args.s11_components))
    else:
        splits = read_splits(args.base_run / "split.csv", dataset)
        train_rows = splits["train"]
        baseline, base_frequencies = load_curve_model(args.base_run / "best.pt", torch.device("cpu"))
        if not isinstance(baseline, CurveModel) or not np.array_equal(frequencies, base_frequencies):
            raise ValueError("A PCA checkpoint and its original frequency grid are required.")
    windows = tuple(window for _, _, window in valley_slices(frequencies, "S11"))
    windows = single_valley_windows(dataset.curves[train_rows, 1], windows)
    if not windows:
        raise ValueError("The baseline data must have a complete, single-valley S11 window.")

    minimum_indices, centers, depths = landmark_targets(frequencies, dataset.curves[:, 1], windows)
    centers = torch.as_tensor(centers, dtype=torch.float32)
    depths = torch.as_tensor(depths, dtype=torch.float32)
    priority = np.flatnonzero(np.median(depths[train_rows].numpy(), axis=0) <= -20).tolist()
    priority = priority or list(range(len(windows)))
    direct_pca = args.landmark_head == "pca-attention"
    if direct_neural:
        model = baseline
    elif direct_pca:
        model = PCAAttentionModel(baseline, frequencies, windows, freeze_baseline=not args.from_scratch)
        checkpoint_version = 5
    else:
        model = ValleyLandmarkModel(baseline, frequencies, windows, head_type=args.landmark_head,
                                   freeze_baseline=not args.from_scratch,
                                   learned_powers=args.curve_model == "neural-power")
        model.center_ref.copy_(centers[train_rows].mean(0))
        model.center_scale.copy_(centers[train_rows].std(0, correction=0 if len(train_rows) < 2 else 1).clamp_min(0.01))
        model.depth_ref.copy_(depths[train_rows].mean(0) - 3)
        checkpoint_version = 3 if args.landmark_head == "mlp" else 4
    model.to(device)
    if neural:
        architecture = {"format_version": 6, "curve_model": args.curve_model, "neural_points": baseline.points}
    else:
        architecture = {
            "format_version": checkpoint_version,
            "ranks": [baseline.s21_decoder.shape[0], baseline.s11_decoder.shape[0]],
            "s11_valley_windows": [[w.start, w.stop] for w in baseline.s11_valley_windows],
        }

    inputs = torch.as_tensor(dataset.inputs, dtype=torch.float32, device=device)
    target = torch.as_tensor(dataset.curves, dtype=torch.float32, device=device)
    if args.pca_coefficient_weight > 0:
        decoder = baseline.s11_decoder
        component_scale_squared = decoder.square().sum(dim=1).clamp_min(1e-12)
        coefficient_targets = ((target[:, 1] - baseline.curve_mean[1]) @ decoder.T) / component_scale_squared
    centers, depths = centers.to(device), depths.to(device)
    minimum_indices = torch.as_tensor(minimum_indices, device=device)
    if args.valley_loss == "joint":
        real_frequencies = model.frequencies[minimum_indices]
        distance = (model.frequencies[None, None, :] - real_frequencies[:, :, None]).abs()
        acceptable_frequencies = distance <= VALLEY_TOLERANCES[0] + 1e-5
    else:
        acceptable_frequencies = None
    training = torch.as_tensor(train_rows, device=device)
    validation = torch.as_tensor(splits["validation"], device=device)
    weights = torch.from_numpy(frequency_weights(frequencies)).to(device)
    weights[0].mul_(args.s21_loss_weight)
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.015)

    args.out_dir.mkdir(parents=True, exist_ok=False)
    write_split(args.out_dir / "split.csv", dataset, splits)
    training_source = "joint training from scratch" if args.from_scratch else f"frozen baseline {args.base_run}"
    print(f"Device {device} | {len(windows)} S11 windows | {args.curve_model} | {args.landmark_head} head | "
          f"{args.valley_loss} loss | {training_source}", flush=True)
    checkpoint = args.out_dir / "best.pt"
    best_score, best_epoch = math.inf, 0
    with (args.out_dir / "history.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("epoch", "train_loss", "validation_score", "learning_rate"))
        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss = torch.zeros((), device=device)
            order = training[torch.randperm(len(training), device=device)]
            for batch in order.split(args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                geometry = inputs[batch]
                if direct_neural:
                    predicted = baseline_curves = model(geometry)
                    valley_centers, valley_depths = sampled_valley_predictions(predicted[:, 1], model.frequencies, windows)
                elif direct_pca:
                    predicted, baseline_curves, coefficients = model.predict_with_baseline(geometry)
                    valley_centers, valley_depths = sampled_valley_predictions(predicted[:, 1], model.frequencies, windows)
                else:
                    features = baseline.encode(geometry)
                    baseline_curves = baseline.decode(features)
                    predicted, valley_centers, valley_depths = model.refine_windows(geometry, features, baseline_curves)
                base_loss = weighted_loss(predicted, target[batch], baseline.curve_scale, weights,
                                          s11_local_weight=0.02, s11_windows=windows)
                frequency_error = (valley_centers - centers[batch]) / 0.1
                depth_error = (valley_depths - depths[batch]) / 3
                loss = (base_loss
                        + 0.025 * F.smooth_l1_loss(frequency_error, torch.zeros_like(frequency_error), beta=0.5)
                        + 0.02 * F.smooth_l1_loss(depth_error, torch.zeros_like(depth_error), beta=0.5))
                if args.pca_coefficient_weight > 0:
                    coefficient_loss = F.smooth_l1_loss(coefficients, coefficient_targets[batch], beta=0.5)
                    loss = loss + args.pca_coefficient_weight * coefficient_loss
                if args.s11_shape_weight > 0:
                    shape_loss = wrong_slope_loss(predicted[:, 1], model.frequencies, windows, centers[batch])
                    loss = loss + args.s11_shape_weight * shape_loss
                if args.pca_anchor_weight > 0:
                    anchor_loss = weighted_loss(baseline_curves[:, 1:], target[batch, 1:],
                                                baseline.curve_scale[1:], weights[1:])
                    loss = loss + args.pca_anchor_weight * anchor_loss
                if args.valley_loss != "base":
                    accepted = acceptable_frequencies[batch] if acceptable_frequencies is not None else None
                    loss = loss + auxiliary_valley_loss(args.valley_loss, predicted, depth_error, accepted, windows)
                loss.backward()
                optimizer.step()
                total_loss += loss.detach() * len(batch)

            model.eval()
            with torch.inference_mode():
                score = validation_score(model(inputs[validation]), target[validation], model.frequencies,
                                         minimum_indices[validation], depths[validation], windows, priority)
            train_loss = (total_loss / len(training)).item()
            if not math.isfinite(score) or not math.isfinite(train_loss):
                raise ValueError(f"Nonfinite loss at epoch {epoch}.")
            writer.writerow((epoch, train_loss, score, optimizer.param_groups[0]["lr"]))
            stream.flush()
            if score < best_score:
                best_score, best_epoch = score, epoch
                temporary = checkpoint.with_suffix(".tmp")
                torch.save({
                    **architecture,
                    "landmark_head": args.landmark_head,
                    "frequencies_ghz": torch.from_numpy(frequencies),
                    "landmark_windows": [[w.start, w.stop] for w in windows],
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                }, temporary)
                temporary.replace(checkpoint)
            if epoch == 1 or epoch % 25 == 0:
                print(f"Epoch {epoch:4d} | train {train_loss:.5f} | validation {score:.5f}", flush=True)
            if epoch - best_epoch >= args.patience:
                print(f"Early stopping at epoch {epoch}.", flush=True)
                break
            schedule.step()

    model, _ = load_curve_model(checkpoint, device)
    report = {
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "device": str(device),
        "num_frequencies": len(frequencies),
        "split_sizes": {name: len(indices) for name, indices in splits.items()},
        "best_epoch": best_epoch,
        "best_validation_score": best_score,
        "valley_tolerances": {"frequency_ghz": VALLEY_TOLERANCES[0], "depth_db": VALLEY_TOLERANCES[1]},
    }
    for name in ("validation", "test"):
        rows = splits[name]
        actual = dataset.curves[rows]
        predicted = predict_curves(model, dataset.inputs[rows])
        report[name] = curve_metrics(frequencies, predicted, actual, valley_tolerances=VALLEY_TOLERANCES)
        if name == "test":
            write_predictions(args.out_dir / "test_predictions.csv", [dataset.keys[i] for i in rows],
                              dataset.inputs[rows], frequencies, predicted, actual)

    with (args.out_dir / "metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Best epoch {best_epoch}; test S11 MAE {report['test']['S11']['mae_db']:.4f} dB")
    print(f"Results: {args.out_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-run", type=Path, help="PCA training directory with best.pt and split.csv")
    source.add_argument("--from-scratch", action="store_true", help="Train the PCA and valley heads jointly")
    parser.add_argument("--split-file", type=Path, help="Reuse a split.csv for joint training")
    parser.add_argument("--val-size", type=int, default=50)
    parser.add_argument("--test-size", type=int, default=50)
    parser.add_argument("--s21-components", type=int, default=8)
    parser.add_argument("--s11-components", type=int, default=48)
    parser.add_argument("--s21-loss-weight", type=float, default=1, help="Relative weight of the S21 curve loss")
    parser.add_argument("--pca-anchor-weight", "--anchor-weight", type=float, default=0,
                        help="Auxiliary S11 loss on the baseline curve during joint training")
    parser.add_argument("--curve-model", choices=("pca", "neural-direct", "neural-refine", "neural-power"),
                        default="pca")
    parser.add_argument("--neural-points", type=int, default=0,
                        help="Points predicted by each neural readout, or 0 for every frequency")
    parser.add_argument("--data-dir", type=Path, default=Path("datas"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/s11_landmarks"))
    parser.add_argument("--landmark-head",
                        choices=("mlp", "shared-linear", "window-mlp", "attention", "depth-attention", "depth-mlp",
                                 "pca-attention"))
    parser.add_argument("--pca-coefficient-weight", type=float, default=0,
                        help="Supervise the fused S11 PCA coefficients in pca-attention")
    parser.add_argument("--s11-shape-weight", type=float, default=0,
                        help="Penalize reversed slopes away from the S11 valley center in direct-output models")
    parser.add_argument("--valley-loss", choices=("base", "tail", "joint"), default="base")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:N, or mps")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.curve_model != "pca":
        if not args.from_scratch or args.landmark_head is not None:
            parser.error("Neural curve models require --from-scratch and select their own head.")
        args.landmark_head = "direct" if args.curve_model == "neural-direct" else "depth-attention"
    else:
        args.landmark_head = args.landmark_head or "mlp"
        if args.neural_points:
            parser.error("--neural-points requires a neural curve model.")
    if args.neural_points < 0 or args.neural_points == 1:
        parser.error("--neural-points must be 0 or at least 2.")
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        parser.error("Epochs, patience, batch size, and threads must be positive.")
    if not math.isfinite(args.lr) or args.lr <= 0 or args.seed < 0:
        parser.error("Learning rate must be finite and positive, and the seed must be nonnegative.")
    if not math.isfinite(args.pca_anchor_weight) or args.pca_anchor_weight < 0:
        parser.error("--pca-anchor-weight must be finite and nonnegative.")
    if not math.isfinite(args.s11_shape_weight) or args.s11_shape_weight < 0:
        parser.error("--s11-shape-weight must be finite and nonnegative.")
    if not math.isfinite(args.pca_coefficient_weight) or args.pca_coefficient_weight < 0:
        parser.error("--pca-coefficient-weight must be finite and nonnegative.")
    if args.pca_coefficient_weight > 0 and args.landmark_head != "pca-attention":
        parser.error("--pca-coefficient-weight requires --landmark-head pca-attention.")
    if args.s11_shape_weight > 0 and args.landmark_head not in {"pca-attention", "direct"}:
        parser.error("--s11-shape-weight requires a direct-output model.")
    if not math.isfinite(args.s21_loss_weight) or args.s21_loss_weight <= 0:
        parser.error("--s21-loss-weight must be finite and positive.")
    if not args.from_scratch and (args.pca_anchor_weight > 0 or args.s21_loss_weight != 1 or args.split_file is not None):
        parser.error("Nondefault curve weights and --split-file require --from-scratch.")
    try:
        run_training(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
