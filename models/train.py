#!/usr/bin/env python3
"""Unified entrypoint for training and evaluating the four retrieval models.

    python models/train.py --model laion_clap --gender both
    python models/train.py --model all --gender female --seed 42

Each model runs in its own subprocess with its own working directory. That is
not incidental -- it is required:

* ``laion_clap`` and ``voiceclap`` both contain modules named ``clap_model.py``,
  ``clap_dataset.py`` and ``train_clap.py``. Imported in one process, the second
  model would silently receive the first model's cached modules.
* ``mga_clap`` imports its own subpackage as ``from models.ase_model import ASE``,
  which collides with this top-level ``models`` package.
* ``slap`` requires its own directory as cwd for Hydra config discovery and for
  the ``.project-root`` marker that ``rootutils`` searches for.

Subprocess isolation sidesteps all three without editing any model's imports.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent
REPO_ROOT = MODELS_DIR.parent

sys.path.insert(0, str(MODELS_DIR))

from common.cli import add_common_args, resolve_output_dir
from common.constants import GENDER_CHOICES


@dataclass(frozen=True)
class ModelSpec:
    """How to invoke one model's training script."""

    name: str
    script: str
    #: Hydra config-group selections, for SLAP only. Empty means argparse-style.
    hydra_overrides: tuple[str, ...] = field(default=())
    #: Paths, relative to the model directory, that must exist before training.
    #: Checked up front so a missing asset reports itself instead of surfacing
    #: as a cryptic Hydra composition error or a mid-run torch.load failure.
    required_assets: tuple[tuple[str, str], ...] = field(default=())

    @property
    def directory(self) -> Path:
        return MODELS_DIR / self.name

    @property
    def uses_hydra(self) -> bool:
        return bool(self.hydra_overrides)

    def missing_assets(self) -> list[tuple[str, str]]:
        return [
            (p, why)
            for p, why in self.required_assets
            if not (self.directory / p).exists()
        ]


HTSAT_CKPT_NOTE = (
    "HTS-AT AudioSet checkpoint. Not vendored in this repo; obtain it from the "
    "HTS-AT release (RetroCirce/HTS-Audio-Transformer), the same file WavCaps uses."
)

MODELS: dict[str, ModelSpec] = {
    "laion_clap": ModelSpec(name="laion_clap", script="train_clap.py"),
    "voiceclap": ModelSpec(name="voiceclap", script="train_clap.py"),
    "mga_clap": ModelSpec(
        name="mga_clap",
        script="pretrain.py",
        required_assets=(
            ("pretrained_models/HTSAT_AudioSet_Saved_6.ckpt", HTSAT_CKPT_NOTE),
        ),
    ),
    "slap": ModelSpec(
        name="slap",
        script="src/train.py",
        hydra_overrides=(
            "data=rasa",
            "model=slap",
            "model/audio_encoder=htsat_audioset_slap",
            "model/text_encoder=muril_slap",
            "trainer=hindi",
        ),
        required_assets=(
            (
                "src/data/rasa_dataset.py",
                (
                    "RasaDataModule. Absent from every branch; referenced by the "
                    "archived config of the 170-epoch run at "
                    "logs/xps/4e404023/.hydra/config.yaml."
                ),
            ),
            (
                "configs/data/rasa.yaml",
                "Hydra data config group selected by `data=rasa`.",
            ),
            (
                ".project-root",
                "Empty marker file required by rootutils; create with `touch`.",
            ),
            ("pretrained/HTSAT_AudioSet_Saved_6.ckpt", HTSAT_CKPT_NOTE),
        ),
    ),
}

#: Order used by ``--model all``: cheapest first, so a broken environment
#: surfaces in minutes rather than after a 25-hour SLAP run.
ALL_ORDER: tuple[str, ...] = ("voiceclap", "mga_clap", "laion_clap", "slap")


def build_command(
    spec: ModelSpec, args: argparse.Namespace, output_dir: Path
) -> list[str]:
    """Translate parsed flags into that model's own argument style."""
    command = [sys.executable, spec.script]

    if spec.uses_hydra:
        command.extend(spec.hydra_overrides)
        command.append(f"data.gender={args.gender}")
        command.append(f"paths.output_dir={output_dir}")
        if args.seed is not None:
            command.append(f"seed={args.seed}")
        if args.epochs is not None:
            command.append(f"trainer.max_epochs={args.epochs}")
        if args.batch_size is not None:
            command.append(f"data.dataloader_kwargs.batch_size={args.batch_size}")
        if args.limit is not None:
            command.append(f"data.limit={args.limit}")
        return command

    command.extend(["--gender", args.gender, "--output-dir", str(output_dir)])
    if args.seed is not None:
        command.extend(["--seed", str(args.seed)])
    if args.epochs is not None:
        command.extend(["--epochs", str(args.epochs)])
    if args.batch_size is not None:
        command.extend(["--batch-size", str(args.batch_size)])
    if args.limit is not None:
        command.extend(["--limit", str(args.limit)])
    if args.device is not None:
        command.extend(["--device", args.device])
    return command


def build_env(spec: ModelSpec) -> dict[str, str]:
    """Put ``models/`` on PYTHONPATH so each script can import ``common.*``.

    The model's own directory stays first on ``sys.path`` via cwd, so
    ``mga_clap``'s ``from models.X import Y`` still resolves to its local
    subpackage rather than to this launcher's package.
    """
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(MODELS_DIR), existing) if p)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    return env


def run_model(spec: ModelSpec, args: argparse.Namespace) -> int:
    """Run one model to completion, returning its exit code."""
    script_path = spec.directory / spec.script
    if not script_path.exists():
        print(f"[{spec.name}] SKIPPED: {script_path} does not exist", file=sys.stderr)
        return 127

    missing = spec.missing_assets()
    if missing:
        print(
            f"\n[{spec.name}] CANNOT RUN -- {len(missing)} required file(s) missing:",
            file=sys.stderr,
        )
        for path, why in missing:
            print(f"  - {spec.directory / path}\n      {why}", file=sys.stderr)
        return 78  # EX_CONFIG

    output_dir = resolve_output_dir(
        args.output_dir, model=spec.name, gender=args.gender
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    command = build_command(spec, args, output_dir)
    print(
        f"\n{'=' * 70}\n[{spec.name}] {' '.join(command)}\n  cwd: {spec.directory}\n"
        f"  out: {output_dir}\n{'=' * 70}",
        flush=True,
    )

    started = time.monotonic()
    result = subprocess.run(
        command, cwd=spec.directory, env=build_env(spec), check=False
    )
    elapsed = time.monotonic() - started

    status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"[{spec.name}] {status} in {elapsed / 60:.1f} min", flush=True)
    return result.returncode


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate T2A/A2T retrieval models on Rasa Hindi.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=[*MODELS, "all"],
        help="Which model to run. 'all' runs each in turn, cheapest first.",
    )
    add_common_args(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.gender not in GENDER_CHOICES:
        raise SystemExit(f"--gender must be one of {GENDER_CHOICES}")

    names = ALL_ORDER if args.model == "all" else (args.model,)
    failures: list[str] = []

    for name in names:
        if run_model(MODELS[name], args) != 0:
            failures.append(name)
            if args.model != "all":
                return 1

    if failures:
        print(f"\nFailed: {', '.join(failures)}", file=sys.stderr)
        return 1

    print(f"\nAll runs completed: {', '.join(names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
