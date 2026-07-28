"""Argument definitions shared by the unified launcher and each model script."""

from __future__ import annotations

import argparse
from pathlib import Path

from common.constants import GENDER_CHOICES

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = REPO_ROOT / "runs"


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach the flags every model accepts.

    Kept in one place so ``--gender female`` means exactly the same thing to
    all four models.
    """
    parser.add_argument(
        "--gender",
        choices=GENDER_CHOICES,
        default="both",
        help=(
            "Rasa gender subset for training and in-domain eval. "
            "IndicVoices is never filtered. Default: both (no gender bias)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "Seed all RNGs. Omit to keep each model's existing behavior "
            "(LAION-CLAP and VoiceCLAP unseeded, MGA-CLAP 20, SLAP 1)."
        ),
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Override the epoch count."
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Override the batch size."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Truncate every split to N rows. For environment smoke tests only; "
            "results from a limited run are not comparable to the baselines."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=f"Where to write logs and checkpoints. Default: {DEFAULT_RUNS_DIR}/<model>_<gender>.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Force a device (cuda/cpu/mps). Default: cuda if available, else mps, else cpu.",
    )
    return parser


def resolve_output_dir(output_dir: Path | None, *, model: str, gender: str) -> Path:
    """Choose a run directory, defaulting to ``runs/<model>_<gender>``."""
    if output_dir is not None:
        return output_dir
    return DEFAULT_RUNS_DIR / f"{model}_{gender}"
