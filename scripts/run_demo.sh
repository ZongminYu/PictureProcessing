#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python -m src.train --epochs 5 --sigma 25 || echo "[warn] training skipped/failed; will use random init."
python -m src.infer --sigma 15
python -m src.infer --sigma 25
python -m src.infer --sigma 50
python scripts/make_report.py
echo "[done] Outputs under results/ and report/."
