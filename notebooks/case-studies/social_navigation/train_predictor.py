"""Prepare calibration data for the shipped checkpoint, or train a new predictor."""

import argparse
import pickle
import tempfile
from pathlib import Path

from conformal_region_designer.case_studies.social_navigation.predictors import (
    generate_training_data,
    train_predictor,
)


def prepare_data(save_dir: Path) -> None:
    """Rebuild the training/calibration pool using the checkpoint's simulation settings."""
    path = save_dir / "training_data.pkl"
    if path.is_file():
        print(f"Using existing {path}")
        return
    with (save_dir / "metadata.pkl").open("rb") as f:
        metadata = pickle.load(f)
    fields = (
        "n_episodes", "steps_per_episode", "cooperation_radius",
        "tau", "sequence_length", "seed",
    )
    data = generate_training_data(**{field: metadata[field] for field in fields})
    with tempfile.TemporaryDirectory(dir=save_dir) as tmpdir:
        temporary = Path(tmpdir) / path.name
        with temporary.open("wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
    print(f"Saved {len(data['X_train'])} samples to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare-data-only", action="store_true",
        help="Regenerate the evaluation calibration pool from checkpoint metadata.",
    )
    parser.add_argument(
        "--checkpoint-dir", type=Path,
        default=Path(__file__).resolve().parent / "navigation_predictor",
    )
    args = parser.parse_args()
    if args.prepare_data_only:
        prepare_data(args.checkpoint_dir)
    else:
        train_predictor(save_dir=str(args.checkpoint_dir))
