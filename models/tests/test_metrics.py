"""Check models/common/metrics.py reproduces each legacy implementation.

Legacy code is transcribed verbatim from the pre-refactor files so the
comparison is against what actually produced the committed baselines.
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from common.metrics import evaluate_retrieval, retrieval_metrics


# --- verbatim from laion_clap/train_clap.py (pre-refactor), also SLAP's shape
def legacy_laion_retrieval_metrics(similarity_matrix, ks=(1, 5, 10)):
    ranks = []
    for i in range(similarity_matrix.shape[0]):
        sorted_indices = torch.argsort(similarity_matrix[i], descending=True)
        rank = (sorted_indices == i).nonzero(as_tuple=True)[0].item() + 1
        ranks.append(rank)
    ranks = torch.tensor(ranks)
    metrics = {}
    for k in ks:
        metrics[f"R@{k}"] = (ranks <= k).float().mean().item()
    metrics["MedianRank"] = ranks.median().item()
    metrics["MeanRank"] = ranks.float().mean().item()
    metrics["mAP"] = sum(1.0 / rank.item() for rank in ranks) / len(ranks)
    return metrics


# --- verbatim from mga_clap/tools/utils.py
def legacy_mga_t2a(audio_embs, cap_embs):
    num_audios = audio_embs.shape[0]
    ranks = np.zeros(num_audios)
    for index in range(num_audios):
        queries = cap_embs[index : index + 1]
        d = (
            torch.nn.functional.normalize(torch.Tensor(queries), dim=-1)
            @ torch.nn.functional.normalize(torch.Tensor(audio_embs), dim=-1).t()
        ).numpy()
        inds = np.argsort(d[0])[::-1]
        ranks[index] = np.where(inds == index)[0][0]
    r1 = len(np.where(ranks < 1)[0]) / len(ranks)
    r5 = len(np.where(ranks < 5)[0]) / len(ranks)
    r10 = len(np.where(ranks < 10)[0]) / len(ranks)
    r50 = len(np.where(ranks < 50)[0]) / len(ranks)
    mAP = np.mean(1 / (ranks + 1))
    meanr = ranks.mean() + 1
    return r1, r5, r10, r50, meanr, mAP


TOL = 1e-6  # legacy reduced in float32; this module reduces in float64


def main() -> int:
    rng = np.random.default_rng(0)
    failures = []

    for trial, n in enumerate([7, 64, 200, 501]):
        dim = 32
        audio = torch.tensor(rng.normal(size=(n, dim)), dtype=torch.float32)
        # Correlate text with audio so ranks span a realistic range.
        text = audio + torch.tensor(
            rng.normal(scale=1.4, size=(n, dim)), dtype=torch.float32
        )

        t2a_new, a2t_new = evaluate_retrieval(audio, text)

        # --- vs LAION/SLAP
        an = torch.nn.functional.normalize(audio, dim=-1)
        tn = torch.nn.functional.normalize(text, dim=-1)
        sim_a2t = an @ tn.t()
        a2t_old = legacy_laion_retrieval_metrics(sim_a2t)
        t2a_old = legacy_laion_retrieval_metrics(sim_a2t.t())

        for key in ("R@1", "R@5", "R@10"):
            for name, new, old in (
                ("t2a", t2a_new, t2a_old),
                ("a2t", a2t_new, a2t_old),
            ):
                if abs(new[key] - old[key]) > TOL:
                    failures.append(
                        f"n={n} LAION {name} {key}: {new[key]} != {old[key]}"
                    )
        for name, new, old in (("t2a", t2a_new, t2a_old), ("a2t", a2t_new, a2t_old)):
            if abs(new["MeanR"] - old["MeanRank"]) > TOL:
                failures.append(
                    f"n={n} LAION {name} MeanR: {new['MeanR']} != {old['MeanRank']}"
                )
            if abs(new["mAP"] - old["mAP"]) > TOL:
                failures.append(f"n={n} LAION {name} mAP: {new['mAP']} != {old['mAP']}")

        # --- vs MGA-CLAP
        r1, r5, r10, r50, meanr, mAP = legacy_mga_t2a(audio.numpy(), text.numpy())
        for key, old_val in (("R@1", r1), ("R@5", r5), ("R@10", r10), ("R@50", r50)):
            if abs(t2a_new[key] - old_val) > TOL:
                failures.append(f"n={n} MGA t2a {key}: {t2a_new[key]} != {old_val}")
        if abs(t2a_new["MeanR"] - meanr) > TOL:
            failures.append(f"n={n} MGA t2a MeanR: {t2a_new['MeanR']} != {meanr}")
        if abs(t2a_new["mAP"] - mAP) > TOL:
            failures.append(f"n={n} MGA t2a mAP: {t2a_new['mAP']} != {mAP}")

        print(
            f"n={n:4d}  t2a R@1={t2a_new['R@1']:.4f}  a2t R@1={a2t_new['R@1']:.4f}  "
            f"MedR={t2a_new['MedR']:.1f}  mAP={t2a_new['mAP']:.4f}"
        )

    # Sanity: a perfect ranking must score 1.0 everywhere.
    identity = torch.eye(50)
    perfect = retrieval_metrics(identity)
    if perfect["R@1"] != 1.0 or perfect["MedR"] != 1.0 or perfect["mAP"] != 1.0:
        failures.append(f"identity matrix did not score perfectly: {perfect}")

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  ", f)
        return 1
    print("\nAll metric definitions match the legacy implementations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
