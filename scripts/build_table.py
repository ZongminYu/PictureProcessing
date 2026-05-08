"""Generate a Markdown table snippet from results/metrics.csv to be embedded in the report."""
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "metrics.csv"
OUT = ROOT / "report" / "metrics_table.md"


def main():
    if not CSV.exists():
        print("[warn] metrics.csv missing")
        return
    df = pd.read_csv(CSV)
    pivots = []
    for sigma, sub in df.groupby("sigma"):
        agg = sub.groupby("method")[["psnr", "ssim"]].mean().round(3)
        agg = agg.sort_values("psnr", ascending=False)
        pivots.append((int(sigma), agg))

    lines = []
    for sigma, agg in pivots:
        lines.append(f"### σ={sigma}\n")
        lines.append("| 方法 | PSNR (dB) | SSIM |")
        lines.append("|------|-----------|------|")
        for m, row in agg.iterrows():
            lines.append(f"| {m} | {row['psnr']:.2f} | {row['ssim']:.3f} |")
        lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] wrote {OUT}")


if __name__ == "__main__":
    main()
