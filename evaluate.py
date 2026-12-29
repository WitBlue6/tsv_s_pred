"""Evaluate a saved checkpoint on its original test cases and plot one comparison."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from data import CHANNELS, INPUT_COLUMNS, load_dataset
from metrics import VALLEY_WINDOWS, curve_metrics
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


def plot_comparison(path, frequencies, actual, predicted, key, geometry, index):
    figure = Figure(figsize=(11.2, 7.6), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    figure.subplots_adjust(left=0.087, right=0.969, top=0.755, bottom=0.092, hspace=0.60, wspace=0.30)
    figure.text(0.087, 0.945, "S-parameter prediction", fontsize=22, weight="bold", color="#172838")
    figure.text(0.087, 0.895, f"Held-out case {index + 1}   |   {key[0]} / {key[1]}",
                fontsize=10.5, color="#435768")
    top_x, top_y, top_angle, bottom_x, bottom_y, bottom_angle = geometry
    figure.text(
        0.087, 0.855,
        f"Top RDL ({top_x:g}, {top_y:g}) µm, {top_angle:g}°    |    "
        f"Bottom RDL ({bottom_x:g}, {bottom_y:g}) µm, {bottom_angle:g}°",
        fontsize=10.5, color="#435768",
    )

    for channel_index, channel in enumerate(CHANNELS):
        low, high = VALLEY_WINDOWS[channel][-1]
        views = (
            ("Full band", np.ones_like(frequencies, dtype=bool)),
            (f"{low:g}–{high:g} GHz detail", (frequencies >= low) & (frequencies <= high)),
        )
        for column, (label, mask) in enumerate(views):
            axis = axes[channel_index, column]
            if np.count_nonzero(mask) < 2:
                axis.set_axis_off()
                continue
            f = frequencies[mask]
            measured, estimate = actual[channel_index, mask], predicted[channel_index, mask]
            mae = np.abs(measured - estimate).mean()
            axis.plot(f, measured, color="#182b3a", linewidth=1.8, label="Simulation")
            axis.plot(f, estimate, color="#c45527", linewidth=1.7, linestyle="--", label="Model")
            axis.set_xlim(f[0], f[-1])
            axis.set_title(f"{channel}   |   {label}   |   MAE {mae:.3f} dB",
                           loc="left", fontsize=10.5, fontweight="bold", pad=10)
            axis.set_xlabel("Frequency (GHz)", fontsize=9.5)
            axis.set_ylabel(f"{channel} (dB)", fontsize=9.5)
            axis.grid(True, color="#e1e7eb", linewidth=0.7)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#9eaeb9")
            axis.tick_params(labelsize=9, colors="#3a4c5a")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.975, 0.958),
                  ncol=2, frameon=False, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180, format="png", facecolor=figure.get_facecolor())


def run_evaluation(args):
    dataset = load_dataset(args.data_dir)
    indices = read_test_indices(args.run_dir / "split.csv", dataset.keys)
    keys = [dataset.keys[index] for index in indices]
    geometries = dataset.inputs[indices]
    if args.list_cases:
        writer = csv.writer(sys.stdout)
        writer.writerow(["index", "batch", "ID", *INPUT_COLUMNS])
        writer.writerows((index, *key, *geometry)
                         for index, (key, geometry) in enumerate(zip(keys, geometries), start=1))
        return

    selected = select_case(args, keys, geometries)
    model, frequencies = load_curve_model(args.run_dir / "best.pt", resolve_device(args.device))
    if not np.array_equal(frequencies, dataset.frequencies):
        raise ValueError("The checkpoint and dataset frequency grids differ.")

    actual = dataset.curves[indices]
    predicted = predict_curves(model, geometries)
    if not np.isfinite(predicted).all():
        raise ValueError("The checkpoint produced a nonfinite prediction.")
    report = curve_metrics(frequencies, predicted, actual)
    plot_path = args.output or args.run_dir / f"test_case_{selected + 1:02d}.png"
    plot_comparison(plot_path, frequencies, actual[selected], predicted[selected],
                    keys[selected], geometries[selected], selected)

    print(f"Test set ({len(keys)} cases)")
    for channel, scores in report.items():
        print(f"  {channel}: MAE {scores['mae_db']:.4f} dB, RMSE {scores['rmse_db']:.4f} dB")
        for band, valley in scores["valleys"].items():
            print(f"    {band.replace('_', ' ')}: curve MAE {valley['mae_db']:.4f} dB, "
                  f"valley frequency MAE {valley['frequency_mae_ghz']:.3f} GHz, "
                  f"valley depth MAE {valley['depth_mae_db']:.3f} dB")
    print(f"Plotted test case {selected + 1}: {' / '.join(keys[selected])}")
    print(f"Comparison: {plot_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("runs/baseline"), help="Contains best.pt and split.csv")
    parser.add_argument("--data-dir", type=Path, default=Path("datas"), help="The original simulation data directory")
    parser.add_argument("--device", default="cpu", help="auto, cpu, cuda, cuda:N, or mps")
    parser.add_argument("--output", type=Path, help="Output PNG path")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--list-cases", action="store_true", help="List the recorded test cases and their input values")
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
