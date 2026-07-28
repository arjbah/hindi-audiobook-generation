"""Shared log formatting.

The timestamp format matches the existing ``train_log.txt`` files exactly so
new runs stay diffable against the committed baselines. The metric line gains
``R@50`` for every model -- previously only MGA-CLAP reported it -- so the four
models' lines are directly comparable.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from loguru import logger

LOG_FORMAT = "{time: YYYY-MM-DD at HH:mm:ss} | {message}"
METRIC_KEYS: tuple[str, ...] = ("R@1", "R@5", "R@10", "R@50", "MedR", "MeanR", "mAP")


def setup_logger(output_dir: Path, filename: str = "train_log.txt") -> Any:
    """Route INFO records to stdout and to ``output_dir/filename``.

    :returns: a logger bound to ``indent=1``, the filter key the existing
        training scripts already use.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    keep = lambda record: record["extra"].get("indent") == 1
    logger.add(sys.stdout, format=LOG_FORMAT, level="INFO", filter=keep)
    logger.add(output_dir / filename, format=LOG_FORMAT, level="INFO", filter=keep)
    return logger.bind(indent=1)


def format_metrics(metrics: dict[str, float]) -> str:
    """Render one direction's metrics in the legacy ``key=value`` style."""
    return ", ".join(
        f"{key}={metrics[key]:.3f}" for key in METRIC_KEYS if key in metrics
    )


def format_retrieval_line(
    epoch: int,
    dataset_name: str,
    t2a: dict[str, float],
    a2t: dict[str, float],
) -> str:
    """Build the per-epoch metric line shared by all four models."""
    return (
        f"Epoch [{epoch}] | {dataset_name} metrics | "
        f"T2A: {format_metrics(t2a)} | "
        f"A2T: {format_metrics(a2t)}"
    )


def format_run_header(*, model: str, gender: str, seed: int | None, epochs: int) -> str:
    """One line recording the settings a result must be interpreted against."""
    return (
        f"Run config | model={model}, gender={gender}, "
        f"seed={'unseeded' if seed is None else seed}, epochs={epochs}"
    )
