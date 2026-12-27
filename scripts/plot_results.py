"""Generate publication-ready matplotlib plots from results/ablation_table.csv."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

LABELS = {
    "minirag_only": "MiniRAG-inspired",
    "modernvbert_only": "ModernVBERT (1x)",
    "naive_rrf": "Naive RRF",
    "plus_visual_graph": "+Opt2 Graph",
    "plus_adaptive_gate": "+Opt2+Margin Gate",
    "plus_logreg_gate": "+Opt2+LogReg Gate",
    "full_system_2x": "Full (2x)",
    "full_system_4x": "Full (4x)",
}


def plot_recall_vs_latency(df: pd.DataFrame) -> None:
    lat_col = "Total_Latency_ms" if "Total_Latency_ms" in df.columns else "Latency_ms"
    fig, ax = plt.subplots(figsize=(9.2, 5.5))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#9d755d", "#b279a2", "#ff9da6"]
    offset_map = {
        "minirag_only": (10, 8),
        "modernvbert_only": (-20, 14),
        "naive_rrf": (10, -18),
        "plus_visual_graph": (-6, 22),
        "plus_adaptive_gate": (-78, 12),
        "plus_logreg_gate": (-10, -28),
        "full_system_2x": (-70, -16),
        "full_system_4x": (-65, 28),
    }
    for i, (_, row) in enumerate(df.iterrows()):
        x = row[lat_col]
        y = row["Recall@5"]
        v = row["variant"]
        ax.scatter(x, y, s=115, color=colors[i % len(colors)], zorder=3, edgecolors="black", linewidth=0.6)
        dx, dy = offset_map.get(v, (8, 8))
        ax.annotate(
            LABELS.get(v, v),
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.2,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7},
        )
    ax.set_xlabel("Mean Total Retrieval Latency (ms / query, pre-warmed caches)")
    ax.set_ylabel("Recall@5")
    ax.set_title("Recall@5 vs. Mean Total Retrieval Latency Across Ablation Variants")
    ax.set_xlim(0, max(df[lat_col]) * 1.15)
    ax.set_ylim(0.75, 0.94)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "recall_vs_latency.png")
    plt.close(fig)


def plot_storage_vs_recall(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 5.5))
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#9d755d", "#b279a2", "#ff9da6"]
    offset_map = {
        "minirag_only": (10, -4),
        "modernvbert_only": (-95, 10),
        "naive_rrf": (-75, -18),
        "plus_visual_graph": (-95, 2),
        "plus_adaptive_gate": (-110, 14),
        "plus_logreg_gate": (-115, -6),
        "full_system_2x": (10, -4),
        "full_system_4x": (10, 4),
    }
    for i, (_, row) in enumerate(df.iterrows()):
        x = row["Visual_Index_MB"]
        y = row["Recall@5"]
        v = row["variant"]
        ax.scatter(x, y, s=115, color=colors[i % len(colors)], zorder=3, edgecolors="black", linewidth=0.6)
        dx, dy = offset_map.get(v, (8, 8))
        ax.annotate(
            LABELS.get(v, v),
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.2,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.7},
        )
    ax.set_xlabel("Visual Index Disk Size (MB)")
    ax.set_ylabel("Recall@5")
    ax.set_title("Visual Index Storage (MB) vs. Recall@5")
    ax.set_xlim(-1.2, 24.5)
    ax.set_ylim(0.75, 0.94)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "storage_vs_recall.png")
    plt.close(fig)


def plot_category_breakdown(cat_df: pd.DataFrame) -> None:
    variants = [v for v in LABELS.keys() if v in set(cat_df["variant"])]
    categories = sorted(cat_df["category"].unique())
    x = np.arange(len(variants))
    width = 0.25 if len(categories) >= 3 else 0.35

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    cat_colors = {"text_only": "#4c78a8", "table_chart": "#f58518", "multi_hop": "#54a24b"}
    for idx, cat in enumerate(categories):
        sub = cat_df[cat_df["category"] == cat].set_index("variant")
        vals = [sub.loc[v, "Recall@5"] if v in sub.index else 0.0 for v in variants]
        offset = (idx - (len(categories) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width, label=cat, color=cat_colors.get(cat, None), edgecolor="black", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[v] for v in variants], rotation=20, ha="right")
    ax.set_ylabel("Recall@5")
    ax.set_ylim(0, 1.05)
    ax.set_title("Recall@5 by Query Category Across Ablation Variants")
    ax.legend(title="Category", frameon=True)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "category_breakdown.png")
    plt.close(fig)


def main() -> None:
    config.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df = pd.read_csv(config.RESULTS_DIR / "ablation_table.csv")
    cat_df = pd.read_csv(config.RESULTS_DIR / "category_breakdown.csv")

    plot_recall_vs_latency(summary_df)
    plot_storage_vs_recall(summary_df)
    plot_category_breakdown(cat_df)
    print(f"[plot_results] Saved 3 plots to {config.PLOTS_DIR}")


if __name__ == "__main__":
    main()
