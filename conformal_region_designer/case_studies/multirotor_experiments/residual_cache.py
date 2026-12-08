"""Residual-only cache for the multirotor conformal comparison.

The current comparison methods use nonconformity scores that depend only on the
prediction residual, never on the input feature ``x``. This cache intentionally
stores only stream and calibration residuals and reconstructs placeholder
inputs when loading them.

Input-dependent nonconformity scores are not compatible with this cache. If
such a score is introduced, the cache must also retain the corresponding input
features and its schema version must be incremented. The schema version must
also be incremented whenever the multirotor data-generation semantics change.
"""

import hashlib
import json
import tempfile

from collections.abc import Callable
from pathlib import Path

import numpy as np


RESIDUAL_CACHE_SCHEMA_VERSION = 1
RESIDUAL_ONLY_SCORE_ASSUMPTION = (
    "Valid only for residual-only nonconformity scores. Input-dependent "
    "nonconformity scores require caching the corresponding input features."
)


def _checkpoint_sha256(checkpoint_path: Path) -> str:
    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def residual_cache_path(cache_dir: Path, seed: int, T: int, k_cal: int) -> Path:
    """Return the residual cache path for one experimental configuration."""
    return cache_dir / f"residuals_seed_{seed}_T_{T}_kcal_{k_cal}.npz"


def _expected_metadata(
    checkpoint_path: Path,
    seed: int,
    T: int,
    k_cal: int,
) -> dict:
    return {
        "schema_version": RESIDUAL_CACHE_SCHEMA_VERSION,
        "cache_kind": "multirotor_residual_only",
        "seed": int(seed),
        "T": int(T),
        "k_calibration": int(k_cal),
        "checkpoint_sha256": _checkpoint_sha256(checkpoint_path),
        "score_assumption": RESIDUAL_ONLY_SCORE_ASSUMPTION,
    }


def _validated_residuals(
    stream_residuals: np.ndarray,
    calibration_residuals: np.ndarray,
    T: int,
    k_cal: int,
) -> tuple[np.ndarray, np.ndarray]:
    stream_residuals = np.asarray(stream_residuals)
    calibration_residuals = np.asarray(calibration_residuals)
    if stream_residuals.shape != (T, 2):
        raise ValueError(
            f"stream residuals must have shape {(T, 2)}, got {stream_residuals.shape}"
        )
    if calibration_residuals.shape != (k_cal, 2):
        raise ValueError(
            f"calibration residuals must have shape {(k_cal, 2)}, "
            f"got {calibration_residuals.shape}"
        )
    if not np.all(np.isfinite(stream_residuals)):
        raise ValueError("stream residuals must be finite")
    if not np.all(np.isfinite(calibration_residuals)):
        raise ValueError("calibration residuals must be finite")
    return stream_residuals, calibration_residuals


def _load_cache(
    path: Path,
    expected_metadata: dict,
    T: int,
    k_cal: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as cached:
            metadata = json.loads(str(cached["metadata"].item()))
            if metadata != expected_metadata:
                return None
            return _validated_residuals(
                cached["stream_residuals"],
                cached["calibration_residuals"],
                T,
                k_cal,
            )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _save_cache(
    path: Path,
    metadata: dict,
    stream_residuals: np.ndarray,
    calibration_residuals: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}-",
            suffix=".npz",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        np.savez_compressed(
            temporary_path,
            metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
            stream_residuals=stream_residuals,
            calibration_residuals=calibration_residuals,
        )
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_or_generate_residuals(
    cache_dir: Path,
    checkpoint_path: Path,
    seed: int,
    T: int,
    k_cal: int,
    generate: Callable[[], tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, bool, Path]:
    """Load residuals or generate and atomically cache them.

    Returns ``(stream_residuals, calibration_residuals, cache_hit, path)``.
    """
    path = residual_cache_path(cache_dir, seed, T, k_cal)
    metadata = _expected_metadata(checkpoint_path, seed, T, k_cal)
    cached = _load_cache(path, metadata, T, k_cal)
    if cached is not None:
        return *cached, True, path

    stream_residuals, calibration_residuals = _validated_residuals(
        *generate(), T, k_cal
    )
    _save_cache(path, metadata, stream_residuals, calibration_residuals)
    return stream_residuals, calibration_residuals, False, path


def make_residual_only_inputs(
    stream_residuals: np.ndarray,
    calibration_residuals: np.ndarray,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Construct placeholder inputs for the residual-only comparison methods."""
    placeholder = np.zeros(1, dtype=float)
    X_stream = np.zeros((len(stream_residuals), 1), dtype=float)
    calibration_data = [(placeholder, residual) for residual in calibration_residuals]
    return X_stream, calibration_data
