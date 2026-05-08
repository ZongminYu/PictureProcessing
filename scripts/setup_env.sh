#!/usr/bin/env bash
set -e
ENV_NAME=imgproc
echo "[setup] Creating conda env '$ENV_NAME' ..."
conda env create -f environment.yml -n "$ENV_NAME" || conda env update -f environment.yml -n "$ENV_NAME"
echo "[setup] Done. Activate with: conda activate $ENV_NAME"
