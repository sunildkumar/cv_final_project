"""CPU sanity baselines using image centroids, never privileged positions.

These establish a readable floor, not GRU/transformer or V-JEPA performance.
"""

import numpy as np

from .synthetic import MotionConfig, MotionDataset


def image_centroids(frames: np.ndarray) -> np.ndarray:
    weights = frames[:, 0].astype(np.float64)
    mass = weights.sum(axis=(1, 2))
    if np.any(mass <= 0):
        raise ValueError("cannot locate an empty frame")
    x = (weights.sum(axis=1) * np.arange(weights.shape[2])).sum(axis=1) / mass
    y = (weights.sum(axis=2) * np.arange(weights.shape[1])).sum(axis=1) / mass
    return np.stack([x, y], axis=1)


def polynomial_forecast(centroids: np.ndarray, config: MotionConfig, degree: int) -> np.ndarray:
    if len(centroids) <= degree:
        raise ValueError("need more observed frames than polynomial degree")
    # Time origin is the last observation; targets are strictly in the future.
    times = (np.arange(config.context_frames) - config.context_frames + 1) * config.dt
    basis = np.vander(times, degree + 1, increasing=True)
    coefficients = np.linalg.lstsq(basis, centroids, rcond=None)[0]
    future = np.array(config.horizons) * config.dt
    return np.vander(future, degree + 1, increasing=True) @ coefficients


def _features(centroids: np.ndarray) -> np.ndarray:
    # Subtract last position to enforce translation equivariance. Learn future
    # displacement as a linear function of observed centroid displacements.
    return np.r_[1.0, (centroids[:-1] - centroids[-1]).ravel()]


def run_baselines(config: MotionConfig) -> dict:
    """Fit a linear temporal regressor on train only, report per-horizon errors."""
    train = MotionDataset(config, "train")
    xs, ys = [], []
    for sample in train:
        centers = image_centroids(sample.frames)
        xs.append(_features(centers))
        ys.append((sample.target_positions - centers[-1]).ravel())
    coefficients = np.linalg.lstsq(np.stack(xs), np.stack(ys), rcond=None)[0]
    report = {
        "input": "intensity centroids extracted from observed raster frames",
        "fit_split": "train", "units": "pixels", "horizons_frames": list(config.horizons),
        "horizons_seconds": (np.array(config.horizons) * config.dt).tolist(),
        "metrics": {},
    }
    for split in config.splits:
        errors = {name: [] for name in ("persistence", "constant_velocity", "linear_fit")}
        if config.context_frames >= 3:
            errors["constant_acceleration"] = []
        speeds = []
        for sample in MotionDataset(config, split.name):
            centers = image_centroids(sample.frames)
            predictions = {
                "persistence": np.broadcast_to(centers[-1], sample.target_positions.shape),
                "constant_velocity": polynomial_forecast(centers, config, 1),
                "linear_fit": (_features(centers) @ coefficients).reshape(-1, 2) + centers[-1],
            }
            if config.context_frames >= 3:
                predictions["constant_acceleration"] = polynomial_forecast(centers, config, 2)
            for name, prediction in predictions.items():
                errors[name].append(prediction - sample.target_positions)
            speeds.append(float(np.linalg.norm(sample.initial_velocity)))
        report["metrics"][split.name] = {
            "size": split.size, "sampled_initial_speed_range": [min(speeds), max(speeds)],
            "baselines": {},
        }
        for name, error in errors.items():
            error = np.stack(error)
            report["metrics"][split.name]["baselines"][name] = {
                "mse_per_coordinate": (error**2).mean(axis=(0, 2)).tolist(),
                "mae_per_coordinate": np.abs(error).mean(axis=(0, 2)).tolist(),
                "mean_euclidean_error": np.linalg.norm(error, axis=2).mean(axis=0).tolist(),
            }
    return report
