"""Deterministic, CPU-only videos of a single object under quadratic motion.

Coordinates are (x, y) pixel centers; x is rightward and y downward. Motion
parameters and observed positions are privileged diagnostics, never model inputs.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class SplitConfig:
    name: str
    size: int
    speed_min: float
    speed_max: float

    def __post_init__(self):
        if not self.name or not self.name.isidentifier():
            raise ValueError("split name must be a Python identifier")
        if type(self.size) is not int or self.size < 1:
            raise ValueError("split size must be a positive integer")
        if not all(math.isfinite(x) for x in (self.speed_min, self.speed_max)):
            raise ValueError("speeds must be finite")
        if not 0 <= self.speed_min <= self.speed_max:
            raise ValueError("require 0 <= speed_min <= speed_max")


@dataclass(frozen=True)
class MotionConfig:
    seed: int = 2026
    width: int = 64
    height: int = 64
    context_frames: int = 8
    dt: float = 1.0
    horizons: tuple[int, ...] = (1, 3, 5)
    shapes: tuple[str, ...] = ("circle", "square")
    radius_min: float = 2.0
    radius_max: float = 4.0
    acceleration_min: float = 0.0
    acceleration_max: float = 0.0
    supersample: int = 4
    splits: tuple[SplitConfig, ...] = (
        SplitConfig("train", 256, 1.0, 2.0),
        SplitConfig("validation", 64, 1.0, 2.0),
        SplitConfig("test", 64, 1.0, 2.0),
        SplitConfig("validation_slow", 64, 0.25, 0.75),
        SplitConfig("validation_fast", 64, 2.5, 3.5),
        SplitConfig("test_slow", 64, 0.25, 0.75),
        SplitConfig("test_fast", 64, 2.5, 3.5),
    )

    def __post_init__(self):
        for name in ("seed", "width", "height", "context_frames", "supersample"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "seed" else 1):
                raise ValueError(f"{name} must be an integer in its valid range")
        if self.context_frames < 2:
            raise ValueError("at least two context frames are required")
        if not self.horizons or any(type(h) is not int or h < 1 for h in self.horizons):
            raise ValueError("horizons must be positive integer frame offsets")
        if tuple(sorted(set(self.horizons))) != self.horizons:
            raise ValueError("horizons must be sorted and unique")
        if not self.shapes or any(s not in ("circle", "square") for s in self.shapes):
            raise ValueError("shapes must contain circle and/or square")
        if len(set(self.shapes)) != len(self.shapes):
            raise ValueError("shapes must be unique")
        values = (self.dt, self.radius_min, self.radius_max,
                  self.acceleration_min, self.acceleration_max)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("motion parameters must be finite")
        if self.dt <= 0 or not 1 <= self.radius_min <= self.radius_max:
            raise ValueError("require dt > 0 and 1 <= radius_min <= radius_max")
        if not 0 <= self.acceleration_min <= self.acceleration_max:
            raise ValueError("require 0 <= acceleration_min <= acceleration_max")
        if not self.splits or len({s.name for s in self.splits}) != len(self.splits):
            raise ValueError("split names must be nonempty and unique")
        # Conservative bound guarantees every sampled motion fits. No rejection
        # sampling, bouncing, wrapping, clipping, or speed-dependent acceptance.
        duration = (self.context_frames - 1 + max(self.horizons)) * self.dt
        travel = max(s.speed_max for s in self.splits) * duration
        travel += 0.5 * self.acceleration_max * duration**2
        available = min(self.width, self.height) - 1 - 2 * self.radius_max
        if travel >= available:
            raise ValueError("motion may leave the canvas: enlarge image or reduce speed, "
                             "acceleration, radius, dt, context, or horizons")

    @classmethod
    def from_dict(cls, values: dict) -> "MotionConfig":
        values = dict(values)
        for field in ("horizons", "shapes"):
            if field in values:
                values[field] = tuple(values[field])
        if "splits" in values:
            values["splits"] = tuple(SplitConfig(**s) for s in values["splits"])
        return cls(**values)

    @classmethod
    def from_json(cls, path: str | Path) -> "MotionConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MotionSample:
    frames: np.ndarray          # uint8 [T, 1, H, W], only observed history
    target_positions: np.ndarray  # float64 [K, 2], exact continuous pixel centers
    observed_positions: np.ndarray  # float64 [T, 2], diagnostic ground truth
    initial_position: np.ndarray
    initial_velocity: np.ndarray  # pixels / second, at time zero
    acceleration: np.ndarray      # pixels / second squared
    radius: float                 # circle radius or square half-side
    shape: str
    sample_id: str

    def model_arrays(self, config: MotionConfig) -> tuple[np.ndarray, np.ndarray]:
        """Normalized float32 inputs and labels; no latent-state leakage.

        Positions are divided by (width - 1, height - 1). This method uses
        the generating config; retain it alongside samples.
        """
        if self.frames.shape != (config.context_frames, 1, config.height, config.width):
            raise ValueError("sample dimensions do not match config")
        scale = np.array([config.width - 1, config.height - 1])
        return self.frames.astype(np.float32) / 255, (self.target_positions / scale).astype(np.float32)


def positions_at(times: np.ndarray, origin: np.ndarray,
                 velocity: np.ndarray, acceleration: np.ndarray) -> np.ndarray:
    """p(t) = p(0) + v(0)t + a t²/2, with times in seconds."""
    times = np.asarray(times, dtype=np.float64)[:, None]
    return origin + times * velocity + 0.5 * times**2 * acceleration


def _extent(velocity: np.ndarray, acceleration: np.ndarray, duration: float):
    """Exact continuous displacement extrema, including acceleration reversals."""
    end = velocity * duration + 0.5 * acceleration * duration**2
    lower, upper = np.minimum(0, end), np.maximum(0, end)
    for axis in range(2):
        if acceleration[axis] != 0:
            turn = -velocity[axis] / acceleration[axis]
            if 0 < turn < duration:
                point = velocity[axis] * turn + 0.5 * acceleration[axis] * turn**2
                lower[axis] = min(lower[axis], point)
                upper[axis] = max(upper[axis], point)
    return lower, upper


def render_frames(positions: np.ndarray, config: MotionConfig,
                  radius: float, shape: str) -> np.ndarray:
    """Area-sampled white silhouettes on black, with subpixel motion."""
    if shape not in ("circle", "square"):
        raise ValueError("unknown shape")
    ss = config.supersample
    # Pixel centers are integer coordinates; samples cover [-.5, +.5].
    xs = (np.arange(config.width * ss) + 0.5) / ss - 0.5
    ys = (np.arange(config.height * ss) + 0.5) / ss - 0.5
    frames = []
    for x, y in positions:
        dx, dy = xs[None, :] - x, ys[:, None] - y
        if shape == "circle":
            mask = dx**2 + dy**2 <= radius**2
        else:
            mask = (np.abs(dx) <= radius) & (np.abs(dy) <= radius)
        coverage = mask.reshape(config.height, ss, config.width, ss).mean(axis=(1, 3))
        frames.append(np.rint(255 * coverage).astype(np.uint8))
    return np.stack(frames)[:, None]


class MotionDataset:
    """Lazy deterministic map-style dataset, without any framework dependency.

    Each (seed, split name, index) gets an independent PCG64 RNG. Access order,
    worker count, and sizes/order of other splits do not change a sample.
    """

    def __init__(self, config: MotionConfig, split: str = "train"):
        self.config = config
        matches = [s for s in config.splits if s.name == split]
        if not matches:
            raise ValueError(f"unknown split: {split}")
        self.split = matches[0]

    def __len__(self) -> int:
        return self.split.size

    def __iter__(self) -> Iterator[MotionSample]:
        return (self[i] for i in range(len(self)))

    def _rng(self, index: int) -> np.random.Generator:
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        digest = hashlib.sha256(self.split.name.encode()).digest()
        entropy = [self.config.seed, index, *np.frombuffer(digest, dtype="<u4").tolist()]
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))

    def _velocity_acceleration(self, rng: np.random.Generator):
        speed = rng.uniform(self.split.speed_min, self.split.speed_max)
        angle = rng.uniform(0, 2 * np.pi)
        velocity = speed * np.array([np.cos(angle), np.sin(angle)])
        magnitude = rng.uniform(self.config.acceleration_min, self.config.acceleration_max)
        angle = rng.uniform(0, 2 * np.pi)
        acceleration = magnitude * np.array([np.cos(angle), np.sin(angle)])
        return velocity, acceleration

    def speed_at(self, index: int, seconds: float) -> float:
        """Return a sample's instantaneous speed in pixels per second without rasterizing it."""
        velocity, acceleration = self._velocity_acceleration(self._rng(index))
        return float(np.linalg.norm(velocity + seconds * acceleration))

    def __getitem__(self, index: int) -> MotionSample:
        c = self.config
        rng = self._rng(index)
        velocity, acceleration = self._velocity_acceleration(rng)
        radius = rng.uniform(c.radius_min, c.radius_max)
        shape = c.shapes[int(rng.integers(len(c.shapes)))]
        observed_times = np.arange(c.context_frames) * c.dt
        target_times = (c.context_frames - 1 + np.array(c.horizons)) * c.dt
        lower, upper = _extent(velocity, acceleration, target_times[-1])
        origin = rng.uniform(radius - lower,
                             np.array([c.width - 1, c.height - 1]) - radius - upper)
        observed = positions_at(observed_times, origin, velocity, acceleration)
        targets = positions_at(target_times, origin, velocity, acceleration)
        return MotionSample(render_frames(observed, c, radius, shape), targets,
                            observed, origin, velocity, acceleration, radius,
                            shape, f"{self.split.name}/{index:06d}")


def save_sample(path: str | Path, sample: MotionSample) -> None:
    """Numeric arrays and Unicode strings only; load with allow_pickle=False."""
    np.savez_compressed(path, **asdict(sample))


def load_sample(path: str | Path) -> MotionSample:
    with np.load(path, allow_pickle=False) as arrays:
        values = {key: arrays[key] for key in arrays.files}
    for key in ("shape", "sample_id", "radius"):
        values[key] = values[key].item()
    return MotionSample(**values)
