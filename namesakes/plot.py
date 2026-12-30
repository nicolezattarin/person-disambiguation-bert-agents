"""Draw results/scores.png and print the results table from the saved test scores."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "one_folder": "Everything in one folder",
    "all_separate": "Every text on its own",
    "lstm": "LSTM on pairs (2023 idea)",
    "bert": "BERT on pairs (2023 idea)",
    "tfidf": "Shared words (TF-IDF)",
    "embedding": "Text similarity (embeddings)",
    "single_prompt": "Language model, one prompt",
    "agent": "Language model, checking agent",
}
INK, MUTED, GREY, TEAL = "#0E1A2B", "#5B6470", "#9AA3AD", "#2B7F79"


def main():
    rows = [json.loads(Path(f"results/{m}.test.json").read_text()) for m in LABELS]
    rows.sort(key=lambda r: r["f1"])
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=200)
    for y, r in enumerate(rows):
        color = TEAL if r["method"] in ("agent", "bert") else GREY
        ax.plot(r["f1_interval"], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(r["f1"], y, "o", color=color, ms=9, mec="white", mew=1.5)
        ax.text(1.03, y, f"{r['f1']:.2f}", va="center", ha="left", color=INK, fontsize=10,
                weight="bold" if r["method"] in ("agent", "bert") else "normal")
    ax.set_yticks(range(len(rows)), [LABELS[r["method"]] for r in rows], color=INK, fontsize=10)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Filing score on 40 unseen names (B-cubed F1, bars show the 95% interval)", color=MUTED, fontsize=9)
    ax.tick_params(length=0, labelcolor=INK, labelsize=9.5)
    ax.grid(axis="x", color="#E8EAED", lw=0.8)
    ax.set_axisbelow(True)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    fig.savefig("results/scores.png", facecolor="white")

    print("| Method | Score | 95% interval | Precision | Recall | Names filed perfectly |")
    print("|---|---|---|---|---|---|")
    for r in reversed(rows):
        low, high = r["f1_interval"]
        print(f"| {LABELS[r['method']]} | {r['f1']:.2f} | {low:.2f} to {high:.2f} | {r['precision']:.2f} "
              f"| {r['recall']:.2f} | {r['perfect']} of {r['names']} |")


if __name__ == "__main__":
    main()
