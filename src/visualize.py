"""Plot helpers."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "figure.dpi": 150,
})


def make_qualitative_panel(item, sigma, out_path: Path):
    clean, results = item
    methods = list(results.keys())
    n = len(methods) + 1
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.6))
    axes = np.array(axes).reshape(-1)
    axes[0].imshow(clean, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Clean")
    axes[0].axis("off")
    for i, m in enumerate(methods, start=1):
        axes[i].imshow(results[m], cmap="gray", vmin=0, vmax=1)
        axes[i].set_title(m)
        axes[i].axis("off")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"Qualitative comparison (σ={int(sigma)})")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_bar_chart(df: pd.DataFrame, sigma: float, out_path: Path, metric: str = "psnr"):
    sub = df[df["sigma"] == sigma]
    agg = sub.groupby("method")[metric].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.bar(range(len(agg)), agg.values,
                  color=["#1f77b4" if k != "Noisy" else "#999" for k in agg.index])
    ax.set_xticks(range(len(agg)))
    ax.set_xticklabels(agg.index, rotation=30, ha="right")
    ax.set_ylabel(metric.upper())
    ax.set_title(f"Mean {metric.upper()} across 5 test images (σ={int(sigma)})")
    for b, v in zip(bars, agg.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_psnr_curve(df: pd.DataFrame, out_path: Path):
    agg = df.groupby(["method", "sigma"])["psnr"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for method, g in agg.groupby("method"):
        if method == "Noisy":
            continue
        g = g.sort_values("sigma")
        ax.plot(g["sigma"], g["psnr"], marker="o", label=method)
    ax.set_xlabel("Noise level σ")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("PSNR vs. noise level")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
