"""Evaluate curve amplitudes and the location and depth of each response valley."""

import numpy as np

from data import CHANNELS


VALLEY_TOLERANCES = (0.1, 2.0)  # GHz and dB

VALLEY_WINDOWS = {
    "S21": ((50.0, 54.0),),
    "S11": ((8.0, 15.0), (25.0, 31.0), (39.0, 45.0), (50.0, 57.0)),
}


def frequency_weights(frequencies):
    weights = np.ones((len(CHANNELS), len(frequencies)), dtype=np.float32)
    for index, channel in enumerate(CHANNELS):
        for low, high in VALLEY_WINDOWS[channel]:
            weights[index, (frequencies >= low) & (frequencies <= high)] = 2.0
    return weights / weights.mean(axis=1, keepdims=True)


def valley_slices(frequencies, channel):
    for low, high in VALLEY_WINDOWS[channel]:
        if low < frequencies[0] or high > frequencies[-1]:
            continue
        start = int(np.searchsorted(frequencies, low, side="left"))
        stop = int(np.searchsorted(frequencies, high, side="right"))
        if stop - start >= 3:
            yield low, high, slice(start, stop)


def count_valleys(curves):
    counts = []
    for slope in np.diff(curves, axis=1):
        steps = slope[slope != 0]
        counts.append(np.count_nonzero((steps[:-1] < 0) & (steps[1:] > 0)))
    return np.asarray(counts)


def curve_metrics(frequencies, predicted, measured, *, valley_tolerances=None):
    metrics = {}
    for index, channel in enumerate(CHANNELS):
        estimate, truth = predicted[:, index], measured[:, index]
        error = estimate - truth
        valleys = {}
        for low, high, window in valley_slices(frequencies, channel):
            band = frequencies[window]
            estimated_band, true_band = estimate[:, window], truth[:, window]
            frequency_error = np.abs(band[estimated_band.argmin(axis=1)] - band[true_band.argmin(axis=1)])
            true_depth = true_band.min(axis=1)
            depth_error = np.abs(estimated_band.min(axis=1) - true_depth)
            scores = {
                "mae_db": float(np.abs(error[:, window]).mean()),
                "frequency_mae_ghz": float(frequency_error.mean()),
                "frequency_p95_ghz": float(np.quantile(frequency_error, 0.95)),
                "depth_mae_db": float(depth_error.mean()),
                "depth_p95_db": float(np.quantile(depth_error, 0.95)),
                "extra_valley_cases": int(np.count_nonzero(count_valleys(estimated_band) > count_valleys(true_band))),
            }
            if valley_tolerances is not None:
                frequency_limit, depth_limit = valley_tolerances
                joint = (frequency_error <= frequency_limit + 1e-9) & (depth_error <= depth_limit)
                deep = true_depth <= -40.0
                scores.update({
                    "joint_pass_count": int(joint.sum()),
                    "deep_case_count": int(deep.sum()),
                    "deep_depth_mae_db": float(depth_error[deep].mean()) if deep.any() else None,
                })
            valleys[f"{low:g}-{high:g}_GHz"] = scores
        metrics[channel] = {
            "mae_db": float(np.abs(error).mean()),
            "rmse_db": float(np.sqrt(np.mean(error ** 2))),
            "valleys": valleys,
        }
    return metrics
