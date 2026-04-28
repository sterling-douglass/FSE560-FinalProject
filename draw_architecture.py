"""Generate the system-architecture figure for the paper.

Compact portrait layout sized to render legibly at ~3" wide in a
two-column IEEE-style PDF.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT = os.path.join(os.path.dirname(__file__), "model_artifacts",
                   "architecture.png")


def box(ax, xy, w, h, text, color="#dde7f4", edge="#1f4e79", fontsize=8.5):
    rect = patches.FancyBboxPatch(
        xy, w, h,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=1.0, edgecolor=edge, facecolor=color,
    )
    ax.add_patch(rect)
    cx, cy = xy[0] + w / 2, xy[1] + h / 2
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize,
            color="#0d2a4a")


def arrow(ax, x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", color="#555", lw=1.0),
    )


def hbracket(ax, x_left, x_right, y, label):
    ax.plot([x_left, x_right], [y, y], color="#999", lw=0.8)
    ax.plot([x_left, x_left], [y, y - 0.12], color="#999", lw=0.8)
    ax.plot([x_right, x_right], [y, y - 0.12], color="#999", lw=0.8)
    ax.text((x_left + x_right) / 2, y + 0.08, label, ha="center",
            va="bottom", fontsize=7.5, style="italic", color="#555")


def main():
    fig, ax = plt.subplots(figsize=(5.0, 6.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.2, 12.5)
    ax.axis("off")

    YELLOW = "#fff2cc"   # raw data
    GREEN = "#e2efda"    # ingest scripts
    BLUE = "#deebf7"     # stores
    ORANGE = "#fbe5d6"   # programs
    PINK = "#f4cccc"     # UI

    # --- Row 1: raw inputs (3 boxes, narrower) -----------------------
    raw_y = 11.0
    box(ax, (0.2, raw_y),  3.1, 1.1, "Email threads\n(student queries)", YELLOW)
    box(ax, (3.45, raw_y), 3.1, 1.1, "Work-instruction\n.docx files",     YELLOW)
    box(ax, (6.7, raw_y),  3.1, 1.1, "Synthetic\nintent corpus",          YELLOW)

    # --- Row 2: ingest scripts ---------------------------------------
    ingest_y = 9.4
    box(ax, (0.2, ingest_y),  3.1, 0.9, "ingest_emails.py", GREEN)
    box(ax, (3.45, ingest_y), 3.1, 0.9, "ingest_docs.py",   GREEN)
    box(ax, (6.7, ingest_y),  3.1, 0.9, "data_loader.py",   GREEN)

    arrow(ax, 1.75, raw_y, 1.75, ingest_y + 0.9)
    arrow(ax, 5.0,  raw_y, 5.0,  ingest_y + 0.9)
    arrow(ax, 8.25, raw_y, 8.25, ingest_y + 0.9)

    # --- Row 3: storage ----------------------------------------------
    store_y = 7.7
    box(ax, (0.2, store_y),  3.1, 0.9, "Labeled CSV\n(text, intent)",  BLUE)
    box(ax, (3.45, store_y), 3.1, 0.9, "KB JSON\n(intent, q, a)",       BLUE)
    box(ax, (6.7, store_y),  3.1, 0.9, "Blended\ntraining set",         BLUE)

    arrow(ax, 1.75, ingest_y, 1.75, store_y + 0.9)
    arrow(ax, 5.0,  ingest_y, 5.0,  store_y + 0.9)
    arrow(ax, 8.25, ingest_y, 8.25, store_y + 0.9)
    # CSV merges into blended set
    arrow(ax, 3.3, store_y + 0.45, 6.7, store_y + 0.45)

    # --- Row 4: programs ---------------------------------------------
    prog_y = 5.8
    box(ax, (0.2, prog_y), 4.6, 1.1,
        "AI Aggregator\n(aggregator.py)\nclassifier + retrieval\n+ rules + templates",
        ORANGE, fontsize=8)
    box(ax, (5.2, prog_y), 4.6, 1.1,
        "MLP Intent Classifier\n(model.py)\nTF-IDF → 256 → 128 → 6",
        ORANGE, fontsize=8)

    # KB -> aggregator
    arrow(ax, 5.0, store_y, 3.0, prog_y + 1.1)
    # blended -> classifier
    arrow(ax, 8.25, store_y, 7.5, prog_y + 1.1)
    # classifier -> aggregator
    arrow(ax, 5.2, prog_y + 0.55, 4.8, prog_y + 0.55)

    # --- Row 5: UI ---------------------------------------------------
    ui_y = 4.0
    box(ax, (2.5, ui_y), 5.0, 1.0,
        "Gradio chat UI\n(student-facing, source-cited responses)",
        PINK, fontsize=8.5)
    arrow(ax, 2.5, prog_y, 4.0, ui_y + 1.0)

    # --- Layer brackets on the right --------------------------------
    # bracket at top: raw data, ingest, stores, programs, UI
    pass  # keeping layout tight; row colors carry the meaning

    # --- Legend ------------------------------------------------------
    legend_y = 2.6
    ax.text(0.2, legend_y + 1.0, "Legend", fontsize=8, fontweight="bold",
            color="#222")
    items = [
        (YELLOW, "Raw input"),
        (GREEN,  "Ingest script"),
        (BLUE,   "Storage / dataset"),
        (ORANGE, "Required AI program"),
        (PINK,   "User interface"),
    ]
    for i, (c, label) in enumerate(items):
        x = 0.2
        y = legend_y + 0.6 - i * 0.45
        box(ax, (x, y), 0.7, 0.32, "", c, fontsize=1)
        ax.text(x + 0.85, y + 0.16, label, fontsize=7.8, va="center")

    plt.tight_layout()
    plt.savefig(OUT, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
