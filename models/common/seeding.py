"""Seed control.

``--seed`` defaults to unset, which preserves each model's existing behavior:
LAION-CLAP and VoiceCLAP run unseeded (they contain no seeding code at all),
MGA-CLAP uses seed 20 from ``settings/pretrain.yaml``, and SLAP uses seed 1 via
Hydra. Passing ``--seed`` overrides all of them uniformly.
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

log = logging.getLogger(__name__)


def set_seed(seed: int | None, *, deterministic: bool = False) -> int | None:
    """Seed python, numpy and torch RNGs.

    :param seed: ``None`` leaves every RNG untouched, preserving the model's
        own default behavior.
    :param deterministic: additionally pin cuDNN to deterministic kernels. Off
        by default because it measurably slows convolution-heavy backbones.
    :returns: the seed that was applied, or ``None`` if seeding was skipped.
    """
    if seed is None:
        log.warning(
            "No --seed given; using this model's built-in default. "
            "LAION-CLAP and VoiceCLAP have none, so their runs are not reproducible."
        )
        return None

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    log.info(
        "Seeded python/numpy/torch with %d (deterministic=%s)", seed, deterministic
    )
    return seed
