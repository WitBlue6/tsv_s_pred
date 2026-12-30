"""Evaluate a saved checkpoint and plot separate S21 and S11 comparisons."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from data import CHANNELS, INPUT_COLUMNS, load_dataset
from metrics import VALLEY_TOLERANCES, curve_metrics
from model import load_curve_model, predict_curves, resolve_device


def read_test_indices(path, dataset_keys):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"split", "batch", "ID"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected split, batch, and ID columns.")
        test_keys = []
        seen = set()
        for row in reader:
            key = (row["batch"], row["ID"])
            if not all(key) or key in seen:
                raise ValueError(f"{path}: empty or duplicate case key {key}.")
            seen.add(key)
            if row["split"] == "test":
                test_keys.append(key)
    if not test_keys:
        raise ValueError(f"{path}: no test cases recorded.")
    positions = {key: index for index, key in enumerate(dataset_keys)}
    missing = [key for key in test_keys if key not in positions]
    if missing:
        raise ValueError(f"Test case {missing[0]} is missing. Use the data directory from training.")
    return np.asarray([positions[key] for key in test_keys], dtype=np.int64)


def select_case(args, keys, geometries):
    if args.case is not None:
        matches = [index for index, key in enumerate(keys) if key == tuple(args.case)]
    elif args.geometry is not None:
        matches = np.flatnonzero(np.isclose(geometries, args.geometry, rtol=0, atol=1e-8).all(axis=1))
    else:
        index = args.index if args.index is not None else 1
        if not 1 <= index <= len(keys):
            raise ValueError(f"Test index must be between 1 and {len(keys)}.")
        return index - 1
    if len(matches) != 1:
        raise ValueError("The selection must match exactly one recorded test case. See --list-cases.")
    return int(matches[0])


def plot_comparison(path, channel, frequencies, actual, predicted, key, geometry, index):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(15, 8.5), facecolor="white")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    figure.subplots_adjust(left=0.075, right=0.968, top=0.782, bottom=0.105)
    figure.text(0.075, 0.939, f"{channel} prediction", fontsize=24, weight="bold", color="#172838")
    figure.text(0.075, 0.887, f"Held-out case {index + 1}   |   {key[0]} / {key[1]}",
                fontsize=12, color="#435768")
    top_x, top_y, top_angle, bottom_x, bottom_y, bottom_angle = geometry
    figure.text(
        0.075, 0.849,
        f"Top RDL ({top_x:g}, {top_y:g}) µm, {top_angle:g}°    |    "
        f"Bottom RDL ({bottom_x:g}, {bottom_y:g}) µm, {bottom_angle:g}°",
        fontsize=11.5, color="#435768",
    )

    axis.plot(frequencies, actual, color="#225b85", linewidth=2.6, linestyle="-", label="Simulation")
    axis.plot(frequencies, predicted, color="#d2642b", linewidth=1.6, linestyle="-", label="Model")
    if len(frequencies) > 1:
        axis.set_xlim(frequencies[0], frequencies[-1])
    mae = np.abs(actual - predicted).mean()
    axis.set_title(f"Full band   |   MAE {mae:.3f} dB", loc="left", fontsize=13, fontweight="bold", pad=11)
    axis.set_xlabel("Frequency (GHz)", fontsize=12)
    axis.set_ylabel(f"{channel} (dB)", fontsize=12)
    axis.grid(True, color="#e1e7eb", linewidth=0.7)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#9eaeb9")
    axis.tick_params(labelsize=11, colors="#3a4c5a")

    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.973, 0.953),
                  ncol=2, frameon=False, fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=220, format="png", facecolor=figure.get_facecolor())


def write_test_cases(keys, geometries, case_mae=None):
    writer = csv.writer(sys.stdout)
    header = ["index", "batch", "ID", *INPUT_COLUMNS]
    if case_mae is not None:
        header.extend(f"{channel}_MAE_dB" for channel in CHANNELS)
    writer.writerow(header)
    for index, (key, geometry) in enumerate(zip(keys, geometries)):
        row = [index + 1, *key, *geometry]
        if case_mae is not None:
            row.extend(f"{error:.6f}" for error in case_mae[index])
        writer.writerow(row)


def print_test_metrics(report, sample_count, stream):
    frequency_limit, depth_limit = VALLEY_TOLERANCES
    print(f"Test set ({sample_count} cases)", file=stream)
    print(f"  Joint pass limits: {frequency_limit:g} GHz and {depth_limit:g} dB", file=stream)
    for channel, scores in report.items():
        print(f"  {channel}: MAE {scores['mae_db']:.4f} dB, RMSE {scores['rmse_db']:.4f} dB", file=stream)
        for band, valley in scores["valleys"].items():
            print(f"    {band.replace('_', ' ')}: curve MAE {valley['mae_db']:.4f} dB", file=stream)
            print(f"      Valley frequency error: MAE {valley['frequency_mae_ghz']:.3f} GHz, "
                  f"P95 {valley['frequency_p95_ghz']:.3f} GHz", file=stream)
            print(f"      Valley depth error: MAE {valley['depth_mae_db']:.3f} dB, "
                  f"P95 {valley['depth_p95_db']:.3f} dB", file=stream)
            print(f"      Joint pass: {valley['joint_pass_count']}/{sample_count}", file=stream)
            deep_error = valley["deep_depth_mae_db"]
            if deep_error is not None:
                print(f"      Depth MAE for true minima <= -40 dB: {deep_error:.3f} dB "
                      f"({valley['deep_case_count']} cases)", file=stream)
            print(f"      Extra-valley cases: {valley['extra_valley_cases']}/{sample_count}", file=stream)


def run_evaluation(args):
    dataset = load_dataset(args.data_dir)
    indices = read_test_indices(args.run_dir / "split.csv", dataset.keys)
    keys = [dataset.keys[index] for index in indices]
    geometries = dataset.inputs[indices]
    checkpoint = args.run_dir / "best.pt"
    if args.list_cases and not checkpoint.exists():
        write_test_cases(keys, geometries)
        print(f"Test metrics require the checkpoint at {checkpoint}.", file=sys.stderr)
        return

    selected = None if args.list_cases else select_case(args, keys, geometries)
    model, frequencies = load_curve_model(checkpoint, resolve_device(args.device))
    if not np.array_equal(frequencies, dataset.frequencies):
        raise ValueError("The checkpoint and dataset frequency grids differ.")

    actual = dataset.curves[indices]
    predicted = predict_curves(model, geometries)
    if not np.isfinite(predicted).all():
        raise ValueError("The checkpoint produced a nonfinite prediction.")
    report = curve_metrics(frequencies, predicted, actual, valley_tolerances=VALLEY_TOLERANCES)
    if args.list_cases:
        write_test_cases(keys, geometries, np.abs(predicted - actual).mean(axis=-1))
        sys.stdout.flush()
        print_test_metrics(report, len(keys), sys.stderr)
        return

    basename = args.output or args.run_dir / f"test_case_{selected + 1:02d}.png"
    plot_paths = []
    for channel_index, channel in enumerate(CHANNELS):
        plot_path = basename.with_stem(f"{basename.stem}_{channel}")
        plot_comparison(plot_path, channel, frequencies, actual[selected, channel_index],
                        predicted[selected, channel_index], keys[selected], geometries[selected], selected)
        plot_paths.append(plot_path)

    print_test_metrics(report, len(keys), sys.stdout)
    print(f"Plotted test case {selected + 1}: {' / '.join(keys[selected])}")
    for channel, plot_path in zip(CHANNELS, plot_paths):
        print(f"{channel} comparison: {plot_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/neural_refine"), help="Contains best.pt and split.csv")
    parser.add_argument("--data-dir", type=Path, default=Path("datas"), help="The original simulation data directory")
    parser.add_argument("--device", default="cpu", help="auto, cpu, cuda, cuda:N, or mps")
    parser.add_argument("--output", type=Path, help="Base PNG path with _S21 and _S11 appended to the name")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--list-cases", action="store_true", help="List test cases and their MAE, and print aggregate test metrics")
    selection.add_argument("--index", type=int, help="One-based test case index (default: 1)")
    selection.add_argument("--case", nargs=2, metavar=("BATCH", "ID"), help="Select by exact batch and ID")
    selection.add_argument(
        "--geometry", nargs=6, type=float, metavar=("TOP_X", "TOP_Y", "TOP_ANGLE", "BOT_X", "BOT_Y", "BOT_ANGLE"),
        help="Select by six input values in CSV column order",
    )
    args = parser.parse_args()
    if args.output is not None and args.output.suffix.lower() != ".png":
        parser.error("--output must end in .png.")
    try:
        run_evaluation(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
