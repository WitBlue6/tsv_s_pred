"""Read the simulation CSVs, split geometries, and fit preprocessing."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


INPUT_COLUMNS = (
    "TopX_um", "TopY_um", "TopAngle_deg",
    "BotX_um", "BotY_um", "BotAngle_deg",
)
CHANNELS = ("S21", "S11")


@dataclass(frozen=True)
class Dataset:
    inputs: np.ndarray
    curves: np.ndarray
    frequencies: np.ndarray
    keys: list[tuple[str, str]]
    duplicates: int


def read_table(path, columns=None, require_id=True):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = [field.strip() for field in next(reader, [])]
        if not header or len(set(header)) != len(header):
            raise ValueError(f"{path}: missing or duplicate CSV column names.")
        if require_id and "ID" not in header:
            raise ValueError(f"{path}: missing ID column.")
        if columns is None:
            columns = [field for field in header if field != "ID"]

        missing = set(columns) - set(header)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}.")
        if not columns:
            raise ValueError(f"{path}: no numeric columns.")

        positions = [header.index(field) for field in columns]
        id_position = header.index("ID") if "ID" in header else None
        ids, rows = [], []
        for line, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}:{line}: wrong number of fields.")
            sample_id = row[id_position].strip() if id_position is not None else f"P{len(ids) + 1:04d}"
            if not sample_id:
                raise ValueError(f"{path}:{line}: empty ID.")
            try:
                values = [float(row[index]) for index in positions]
            except ValueError as error:
                raise ValueError(f"{path}:{line}: invalid numeric value.") from error
            ids.append(sample_id)
            rows.append(values)

    values = np.asarray(rows, dtype=np.float64)
    if not ids or len(set(ids)) != len(ids) or not np.isfinite(values).all():
        raise ValueError(f"{path}: empty data, duplicate IDs, or nonfinite values.")
    return ids, values, columns


def read_geometries(path):
    ids, inputs, _ = read_table(path, INPUT_COLUMNS, require_id=False)
    return ids, inputs


def read_curves(path, input_ids):
    ids, curves, columns = read_table(path)
    if set(ids) != set(input_ids):
        raise ValueError(f"{path}: its IDs differ from those in the input CSV.")
    if any(not column.endswith("GHz_dB") for column in columns):
        raise ValueError(f"{path}: expected frequency columns such as 0.1GHz_dB.")
    frequencies = np.asarray([float(column.removesuffix("GHz_dB")) for column in columns])
    if not np.isfinite(frequencies).all() or frequencies[0] <= 0 or np.any(np.diff(frequencies) <= 0):
        raise ValueError(f"{path}: frequencies must be positive and strictly increasing.")
    positions = {sample_id: index for index, sample_id in enumerate(ids)}
    return frequencies, curves[[positions[sample_id] for sample_id in input_ids]]


def load_dataset(root: Path) -> Dataset:
    files = sorted(root.rglob("Input_*.csv"))
    if not files:
        raise ValueError(f"{root}: no Input_*.csv found.")
    files_per_folder = Counter(path.parent for path in files)
    keys, input_rows, curve_rows = [], [], []
    duplicate_count = 0
    seen = {}
    frequency_grid = None
    for path in files:
        suffix = path.stem.removeprefix("Input_")
        batch = path.parent.relative_to(root).as_posix()
        if files_per_folder[path.parent] > 1:
            batch = (path.parent.relative_to(root) / path.stem).as_posix()
        ids, inputs, _ = read_table(path, INPUT_COLUMNS)

        responses = []
        for channel in CHANNELS:
            curve_path = path.with_name(f"{channel}_{suffix}.csv")
            frequencies, curves = read_curves(curve_path, ids)
            if frequency_grid is None:
                frequency_grid = frequencies
            if not np.array_equal(frequencies, frequency_grid):
                raise ValueError(f"{curve_path}: its frequency grid differs from the other CSVs.")
            responses.append(curves)

        for sample_id, geometry, curves in zip(ids, inputs, np.stack(responses, axis=1)):
            geometry_key = tuple(geometry)
            key = (batch, sample_id)
            if geometry_key in seen:
                previous = seen[geometry_key]
                if not np.allclose(curves, curve_rows[previous], rtol=0, atol=1e-5):
                    raise ValueError(f"Identical inputs have conflicting labels: {keys[previous]} and {key}.")
                duplicate_count += 1
                continue
            seen[geometry_key] = len(keys)
            keys.append(key)
            input_rows.append(geometry)
            curve_rows.append(curves)

    return Dataset(np.stack(input_rows), np.stack(curve_rows), frequency_grid, keys, duplicate_count)


def proportional_counts(sizes, total):
    quotas = sizes * (total / sizes.sum())
    counts = np.floor(quotas).astype(int)
    order = np.argsort(-(quotas - counts), kind="stable")
    counts[order[:total - counts.sum()]] += 1
    return counts


def split_dataset(dataset, validation_size, test_size, seed):
    if validation_size < 1 or test_size < 1 or validation_size + test_size >= len(dataset.keys):
        raise ValueError("Train, validation, and test sets must each contain at least one sample.")

    by_batch = {}
    for index, (batch, _) in enumerate(dataset.keys):
        by_batch.setdefault(batch, []).append(index)
    sizes = np.asarray([len(indices) for indices in by_batch.values()])
    validation_counts = proportional_counts(sizes, validation_size)
    test_counts = proportional_counts(sizes - validation_counts, test_size)

    rng = np.random.default_rng(seed)
    splits = {"train": [], "validation": [], "test": []}
    for indices, n_validation, n_test in zip(by_batch.values(), validation_counts, test_counts):
        indices = rng.permutation(indices)
        boundary = n_validation + n_test
        splits["validation"].extend(indices[:n_validation])
        splits["test"].extend(indices[n_validation:boundary])
        splits["train"].extend(indices[boundary:])
    return {name: np.array(indices, dtype=np.int64) for name, indices in splits.items()}


def fit_curve_scaling(inputs, curves):
    input_scale = inputs.std(axis=0)
    input_scale[input_scale < 1e-12] = 1.0
    mean = curves.mean(axis=0)
    curve_scale = np.sqrt(np.mean((curves - mean) ** 2, axis=(0, 2)))
    return {
        "input_mean": inputs.mean(axis=0),
        "input_scale": input_scale,
        "curve_mean": mean,
        "curve_scale": np.maximum(curve_scale, 1e-6),
    }


def fit_preprocessing(inputs, curves, ranks):
    n_cases, _, n_frequencies = curves.shape
    max_rank = min(n_cases - 1, n_frequencies)
    if any(rank < 1 or rank > max_rank for rank in ranks):
        raise ValueError(f"Each PCA rank must be between 1 and {max_rank} for this training set.")

    buffers = fit_curve_scaling(inputs, curves)
    centered = curves - buffers["curve_mean"]
    for index, (channel, rank) in enumerate(zip(CHANNELS, ranks)):
        _, singular_values, basis = np.linalg.svd(centered[:, index], full_matrices=False)
        coefficient_scale = singular_values[:rank] / np.sqrt(n_cases)
        # Folding the coefficient scale into the basis lets each head predict standardized scores.
        buffers[f"{channel.lower()}_decoder"] = coefficient_scale[:, None] * basis[:rank]
    return buffers


def write_predictions(path, keys, inputs, frequencies, predicted, measured=None):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        header = ["batch", "ID", *INPUT_COLUMNS, "Freq_GHz", "S21_dB", "S11_dB"]
        if measured is not None:
            header.extend(("S21_true_dB", "S11_true_dB"))
        writer.writerow(header)
        for index, ((batch, sample_id), geometry, curves) in enumerate(zip(keys, inputs, predicted)):
            for point, frequency in enumerate(frequencies):
                row = [batch, sample_id, *geometry, frequency, *curves[:, point]]
                if measured is not None:
                    row.extend(measured[index, :, point])
                writer.writerow(row)
