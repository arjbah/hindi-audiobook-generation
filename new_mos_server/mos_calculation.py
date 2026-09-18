"""Summarize MOS, NMOS, and EMOS ratings for every available language."""

import json
import statistics
from collections import defaultdict
from pathlib import Path


METRICS = ("MOS", "NMOS", "EMOS")
BASE_DIR = Path(__file__).resolve().parent


def load_scores(results_path):
    with results_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    model_scores = defaultdict(list)
    for stem_data in data.get("stems", {}).values():
        for model, scores in stem_data.items():
            if scores:
                model_scores[model].extend(scores)
    return model_scores


def summarize(scores_by_metric):
    results = defaultdict(dict)
    for metric_name, model_scores in scores_by_metric.items():
        for model, scores in model_scores.items():
            results[model][metric_name] = {
                "mean": statistics.mean(scores),
                "std": statistics.stdev(scores) if len(scores) > 1 else 0.0,
                "length": len(scores),
            }
    return dict(results)


def format_table(title, results):
    lines = [
        title,
        (
            f"{'Model':<20} "
            f"{'MOS':>8} {'Std':>8} {'N':>6} "
            f"{'NMOS':>8} {'Std':>8} {'N':>6} "
            f"{'EMOS':>8} {'Std':>8} {'N':>6}"
        ),
        "-" * 100,
    ]

    for model in sorted(results):
        mos = results[model].get("MOS", {})
        nmos = results[model].get("NMOS", {})
        emos = results[model].get("EMOS", {})
        lines.append(
            f"{model:<20} "
            f"{mos.get('mean', 0):>8.2f} {mos.get('std', 0):>8.2f} {mos.get('length', 0):>6} "
            f"{nmos.get('mean', 0):>8.2f} {nmos.get('std', 0):>8.2f} {nmos.get('length', 0):>6} "
            f"{emos.get('mean', 0):>8.2f} {emos.get('std', 0):>8.2f} {emos.get('length', 0):>6}"
        )
    return "\n".join(lines)


def main():
    languages = sorted(
        folder.name.removesuffix("-audiobook-mos")
        for folder in BASE_DIR.glob("*-audiobook-mos")
        if folder.is_dir()
    )
    if not languages:
        raise FileNotFoundError(f"No language result folders found in {BASE_DIR}")

    all_scores = {metric: defaultdict(list) for metric in METRICS}
    summaries = {}
    tables = []

    for language in languages:
        scores_by_metric = {}
        for metric in METRICS:
            results_path = BASE_DIR / f"{language}-audiobook-{metric.lower()}" / "results.json"
            model_scores = load_scores(results_path)
            scores_by_metric[metric] = model_scores
            for model, scores in model_scores.items():
                all_scores[metric][model].extend(scores)

        summaries[language] = summarize(scores_by_metric)
        tables.append(format_table(language.upper(), summaries[language]))

    summaries["all_languages"] = summarize(all_scores)
    tables.append(format_table("ALL LANGUAGES", summaries["all_languages"]))

    (BASE_DIR / "metrics_summary.json").write_text(
        json.dumps(summaries, indent=4) + "\n", encoding="utf-8"
    )
    (BASE_DIR / "metrics_summary.txt").write_text(
        "\n\n".join(tables) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
