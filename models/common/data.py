"""Dataset loading and gender filtering shared by all four models.

Rasa exposes a free-text ``gender`` column. Its exact spelling for the Hindi
config is unverified -- ``rasa_model_comparison.py`` uses ``"Male"`` and
comments that Hindi has no female samples, while the root README describes
training over "female and male subsets". Rather than trust either, matching is
case- and whitespace-insensitive, every filter logs its before/after counts,
and an empty result is a hard error instead of a silent zero-row train set.
"""

from __future__ import annotations

import logging

from datasets import Dataset, load_dataset

from common.constants import (
    DEFAULT_LANGUAGE,
    GENDER_CHOICES,
    GENDER_COLUMN,
    INDICVOICES_REPO,
    RASA_REPO,
    Gender,
)

log = logging.getLogger(__name__)

__all__ = [
    "GENDER_CHOICES",
    "Gender",
    "GenderFilterError",
    "filter_by_gender",
    "gender_distribution",
    "load_indicvoices",
    "load_rasa",
    "normalize_gender_value",
    "text_column",
]


class GenderFilterError(RuntimeError):
    """Raised when a gender subset cannot be produced from a dataset."""


def normalize_gender_value(value: object) -> str:
    """Fold a raw ``gender`` cell to a comparable token.

    Handles ``"MALE"``, ``" Male "`` and ``"male"`` identically, since the
    on-disk spelling for Rasa Hindi has not been verified.
    """
    return str(value).strip().lower()


def gender_distribution(dataset: Dataset) -> dict[str, int]:
    """Count rows per normalized gender value.

    Used both by the filter's error reporting and by the standalone
    verification step that settles what Rasa Hindi actually contains.
    """
    if GENDER_COLUMN not in dataset.column_names:
        raise GenderFilterError(
            f"Dataset has no {GENDER_COLUMN!r} column; found {dataset.column_names}"
        )

    counts: dict[str, int] = {}
    for value in dataset[GENDER_COLUMN]:
        token = normalize_gender_value(value)
        counts[token] = counts.get(token, 0) + 1
    return counts


def filter_by_gender(dataset: Dataset, gender: Gender, *, label: str) -> Dataset:
    """Restrict ``dataset`` to one gender, or return it untouched for ``both``.

    :param label: human-readable name for this split, used in log lines.
    :raises GenderFilterError: if the requested subset is empty, so that an
        impossible request fails in seconds rather than training on no data.
    """
    if gender not in GENDER_CHOICES:
        raise GenderFilterError(
            f"Unknown gender {gender!r}; expected one of {GENDER_CHOICES}"
        )

    before = len(dataset)
    if gender == "both":
        log.info("%s: %d rows (gender=both, unfiltered)", label, before)
        return dataset

    distribution = gender_distribution(dataset)
    if gender not in distribution:
        raise GenderFilterError(
            f"{label}: no rows with gender={gender!r}. "
            f"Present values: {distribution}. "
            f"If this is Rasa Hindi, it may be single-gender -- see the note in "
            f"models/README.md before assuming this is a bug."
        )

    filtered = dataset.filter(
        lambda row: normalize_gender_value(row[GENDER_COLUMN]) == gender,
        desc=f"Filtering {label} to gender={gender}",
    )

    after = len(filtered)
    if after == 0:
        raise GenderFilterError(f"{label}: gender={gender!r} produced an empty split")

    log.info("%s: %d -> %d rows after gender=%s", label, before, after, gender)
    return filtered


def _truncate(dataset: Dataset, limit: int | None, *, label: str) -> Dataset:
    """Take the first ``limit`` rows, for smoke tests that must not train fully."""
    if limit is None or limit >= len(dataset):
        return dataset
    log.warning(
        "%s: TRUNCATED to %d rows (--limit); results are not comparable", label, limit
    )
    return dataset.select(range(limit))


def load_rasa(
    split: str,
    gender: Gender = "both",
    *,
    language: str = DEFAULT_LANGUAGE,
    limit: int | None = None,
) -> Dataset:
    """Load a Rasa split, gender-filtered.

    Applied to both train and test so that in-domain evaluation matches the
    population the model was trained on.
    """
    label = f"Rasa/{language}/{split}"
    dataset = load_dataset(RASA_REPO, language, split=split)
    dataset = filter_by_gender(dataset, gender, label=label)
    return _truncate(dataset, limit, label=label)


def load_indicvoices(
    split: str = "test",
    *,
    language: str = DEFAULT_LANGUAGE,
    limit: int | None = None,
) -> Dataset:
    """Load an IndicVoices split.

    Deliberately never gender-filtered: it is the fixed out-of-domain probe, so
    holding it constant keeps that column comparable across gender settings.
    """
    label = f"IndicVoices/{language}/{split}"
    dataset = load_dataset(INDICVOICES_REPO, language, split=split)
    return _truncate(dataset, limit, label=label)


def text_column(dataset_name: str) -> str:
    """Return the transcript column, which differs between the two corpora."""
    if dataset_name == "rasa":
        return "text"
    if dataset_name == "indicvoices":
        return "normalized"
    raise ValueError(f"Unknown dataset {dataset_name!r}")
