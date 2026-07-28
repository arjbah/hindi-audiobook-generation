"""Device and autocast helpers.

LAION-CLAP and VoiceCLAP hardcoded ``device_type="cuda"`` in their autocast
blocks while selecting ``cpu`` as a fallback device, so any CPU run crashed.
These helpers derive the autocast device from the actual device. On CUDA the
behavior is bit-identical to the original, so reported numbers cannot move.
"""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager, nullcontext

import torch

log = logging.getLogger(__name__)


def resolve_device(requested: str | None = None) -> torch.device:
    """Pick a device, preferring CUDA, then Apple MPS, then CPU."""
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(
    device: torch.device, dtype: torch.dtype = torch.bfloat16
) -> AbstractContextManager[None]:
    """Return an autocast context appropriate for ``device``.

    CPU autocast with bfloat16 is supported but slow, and MPS has no autocast
    at all, so both fall back to a no-op. Smoke tests therefore run in fp32
    while GPU training keeps the original mixed precision.
    """
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=dtype)
    log.info("Autocast disabled on %s; running in float32", device.type)
    return nullcontext()
