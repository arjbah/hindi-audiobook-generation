"""Plot completed evaluations by language as an SVG bar chart.

Run ``python completed_evaluations_histogram.py`` from any directory. The chart
is written beside this script as ``completed_evaluations_histogram.svg``.
Only participants who submitted all ten required responses are counted.
"""

import csv
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = BASE_DIR / "completed_evaluations_histogram.svg"
RESPONSES_PER_EVALUATION = 10


def completed_evaluation_counts():
    folders = sorted(BASE_DIR.glob("*-audiobook-mos"))
    languages = [folder.name.removesuffix("-audiobook-mos") for folder in folders if folder.is_dir()]
    if not languages:
        raise FileNotFoundError(f"No language evaluation folders found in {BASE_DIR}")

    counts = {}
    required_orders = set(range(RESPONSES_PER_EVALUATION))
    for language in languages:
        csv_path = BASE_DIR / f"{language}-audiobook-mos" / "tables" / "responses.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)

        answered_orders = defaultdict(set)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if not row["Response"].strip() or not row["Stem"].startswith(f"{language}/"):
                    continue
                try:
                    order = int(row["OrderAsked"])
                except (TypeError, ValueError):
                    continue
                answered_orders[row["Participant"]].add(order)

        counts[language] = sum(
            required_orders.issubset(orders) for orders in answered_orders.values()
        )
    return counts


def write_chart(counts):
    width = 850
    left = 170
    right = 75
    top = 115
    row_height = 48
    bar_height = 27
    chart_width = width - left - right
    chart_height = row_height * len(counts)
    bottom = top + chart_height
    height = bottom + 80
    largest = max(counts.values(), default=0)
    scale_max = max(1, largest)
    tick_step = max(1, (scale_max + 4) // 5)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<text x="40" y="48" font-family="Arial, sans-serif" font-size="26" font-weight="bold" fill="#14213d">Completed evaluations by language</text>',
        f'<text x="40" y="77" font-family="Arial, sans-serif" font-size="14" fill="#526176">{sum(counts.values())} completed evaluations (all {RESPONSES_PER_EVALUATION} responses submitted)</text>',
    ]

    for tick in range(0, scale_max + 1, tick_step):
        x = left + chart_width * tick / scale_max
        lines.extend([
            f'<line x1="{x:.1f}" y1="{top - 12}" x2="{x:.1f}" y2="{bottom}" stroke="#dbe3ec"/>',
            f'<text x="{x:.1f}" y="{bottom + 26}" text-anchor="middle" font-family="Arial, sans-serif" font-size="12" fill="#526176">{tick}</text>',
        ])

    for index, (language, count) in enumerate(counts.items()):
        y = top + index * row_height
        bar_width = chart_width * count / scale_max
        lines.extend([
            f'<text x="{left - 16}" y="{y + 20}" text-anchor="end" font-family="Arial, sans-serif" font-size="15" fill="#14213d">{escape(language.title())}</text>',
            f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" height="{bar_height}" rx="4" fill="#2a9d8f"/>',
            f'<text x="{left + bar_width + 10:.1f}" y="{y + 20}" font-family="Arial, sans-serif" font-size="14" font-weight="bold" fill="#14213d">{count}</text>',
        ])

    lines.extend([
        f'<text x="{left + chart_width / 2:.1f}" y="{height - 18}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13" fill="#526176">Number of completed evaluations</text>',
        '</svg>',
    ])
    OUTPUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_chart(completed_evaluation_counts())
