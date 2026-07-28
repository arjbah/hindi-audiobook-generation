"""Unified text-to-audio and audio-to-text retrieval metrics.

The four models already agreed on the substance -- all build
``sim[i][j] = audio_i . text_j``, treat rows as A2T and the transpose as T2A,
and report ``mean(1/rank)`` as mAP (equivalent to MRR when there is exactly one
relevant item per query, which is the case here). They differed only in
presentation: MGA-CLAP also reported R@50, and computed MedR as
``floor(median) + 1`` over 0-indexed ranks while the others took a torch median
over 1-indexed ranks. Those two can disagree by 1 on even-sized splits.

This module standardizes on the ordinary median of 1-indexed ranks and always
emits R@50, so every model's numbers are directly comparable.
"""

from __future__ import annotations

import numpy as np
import torch

DEFAULT_KS: tuple[int, ...] = (1, 5, 10, 50)


def ranks_from_similarity(similarity: torch.Tensor) -> np.ndarray:
    """Return the 1-indexed rank of the correct match for each query row.

    Assumes the ground-truth pairing is the diagonal, i.e. row ``i`` should
    retrieve column ``i``, which holds for all four models' eval sets.
    """
    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError(
            f"Retrieval metrics need a square query-by-candidate matrix, got {tuple(similarity.shape)}"
        )

    similarity = similarity.detach().float().cpu()
    targets = torch.arange(similarity.shape[0]).unsqueeze(1)
    sorted_indices = similarity.argsort(dim=1, descending=True)
    return ((sorted_indices == targets).long().argmax(dim=1) + 1).numpy()


def metrics_from_ranks(
    ranks: np.ndarray, ks: tuple[int, ...] = DEFAULT_KS
) -> dict[str, float]:
    """Summarize 1-indexed ranks as the standard retrieval metric set."""
    ranks = np.asarray(ranks, dtype=np.float64)
    metrics = {f"R@{k}": float((ranks <= k).mean()) for k in ks}
    metrics["MedR"] = float(np.median(ranks))
    metrics["MeanR"] = float(ranks.mean())
    metrics["mAP"] = float(np.mean(1.0 / ranks))
    return metrics


def retrieval_metrics(
    similarity: torch.Tensor, ks: tuple[int, ...] = DEFAULT_KS
) -> dict[str, float]:
    """Compute metrics for a single direction, with queries along the rows."""
    return metrics_from_ranks(ranks_from_similarity(similarity), ks)


def evaluate_retrieval(
    audio_embeddings: torch.Tensor,
    text_embeddings: torch.Tensor,
    ks: tuple[int, ...] = DEFAULT_KS,
) -> tuple[dict[str, float], dict[str, float]]:
    """Score both retrieval directions from paired embeddings.

    Embeddings are L2-normalized here, so callers may pass either normalized or
    unnormalized vectors; any positive logit scale is irrelevant because it
    cannot change the ordering within a row.

    :returns: ``(t2a, a2t)`` metric dicts, matching the reporting order used in
        every existing training log.
    """
    if audio_embeddings.shape[0] != text_embeddings.shape[0]:
        raise ValueError(
            "Retrieval needs one matching text per audio, got "
            f"{audio_embeddings.shape[0]} audio and {text_embeddings.shape[0]} text embeddings"
        )

    audio = torch.nn.functional.normalize(
        audio_embeddings.detach().float().cpu(), dim=-1
    )
    text = torch.nn.functional.normalize(text_embeddings.detach().float().cpu(), dim=-1)

    similarity_a2t = audio @ text.t()
    a2t = retrieval_metrics(similarity_a2t, ks)
    t2a = retrieval_metrics(similarity_a2t.t(), ks)
    return t2a, a2t
