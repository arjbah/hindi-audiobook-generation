"""Dependency-free constants.

Kept separate from ``data.py`` so the launcher and ``--help`` work without
importing ``datasets`` and ``torch``.
"""

from __future__ import annotations

from typing import Literal, get_args

Gender = Literal["male", "female", "both"]
GENDER_CHOICES: tuple[str, ...] = get_args(Gender)

RASA_REPO = "ai4bharat/Rasa"
INDICVOICES_REPO = "ai4bharat/indicvoices_r"
DEFAULT_LANGUAGE = "Hindi"
GENDER_COLUMN = "gender"
