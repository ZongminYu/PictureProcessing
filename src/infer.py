"""Run all denoising methods on test images, compute metrics, save figures."""
from __future__ import annotations
import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from .utils import get_test_images, add_gaussian_noise, save_image, FIG_DIR, RESULTS_DIR, ROOT
from .metrics import psnr, ssim
from .traditional import METHODS as TRAD
from .dncnn import DnCNN

CKPT_DIR = ROOT / "results" / "ckpt"


def load_dncnn(sigma: float) -> tuple[DnCNN | None, str]:
    ckpt = CKPT_DIR / f"dncnn_sigma{int(sigma)}.pt"
    if not ckpt.exists():
        return None, f"no checkpoint at {ckpt}"
    obj = torch.load(ckpt, map_location="cpu")
    model = DnCNN(depth=obj.get("depth", 10), n_channels=64, image_channels=1)
    model.load_state_dict(obj["state_dict"])
    model.eval()
    return model, str(ckpt)


@torch.no_grad()
def dncnn_denoise(model: DnCNN, img: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()
    out = model(t).squeeze().cpu().numpy()
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def run(sigma: float):
    images = get_test_images()
    model, info = load_dncnn(sigma)
    print(f"[infer] sigma={sigma}, dncnn: {info}")

    rows = []
    qual_panel = {}  # name -> dict[method -> img]
    for name, clean in images.items():
        noisy = add_gaussian_noise(clean, sigma=sigma, seed=42)
        results = {"Noisy": noisy}
        timings = {"Noisy": 0.0}
        for mname, fn in TRAD.items():
            t0 = time.time()
            out = fn(noisy, sigma)
            timings[mname] = time.time() - t0
            results[mname] = np.clip(out, 0.0, 1.0)
        if model is not None:
            t0 = time.time()
            results["DnCNN"] = dncnn_denoise(model, noisy)
            timings["DnCNN"] = time.time() - t0

        for mname, out in results.items():
            rows.append({
                "image": name,
                "method": mname,
                "sigma": sigma,
                "psnr": psnr(clean, out),
                "ssim": ssim(clean, out),
                "time_s": timings[mname],
            })
        qual_panel[name] = (clean, results)

        # save per-image example panel for the first image only
        if name == "camera":
            save_image(clean, FIG_DIR / f"{name}_clean.png")
            for mname, out in results.items():
                safe = mname.replace("/", "_").replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
                save_image(out, FIG_DIR / f"{name}_sigma{int(sigma)}_{safe}.png")

    df = pd.DataFrame(rows)
    csv = RESULTS_DIR / "metrics.csv"
    if csv.exists():
        old = pd.read_csv(csv)
        df = pd.concat([old[old["sigma"] != sigma], df], ignore_index=True)
    df.to_csv(csv, index=False)
    print(df.groupby("method")[["psnr", "ssim"]].mean().round(3))

    # Build qualitative comparison figure for camera image
    from .visualize import make_qualitative_panel, make_bar_chart, make_psnr_curve
    make_qualitative_panel(qual_panel["camera"], sigma, FIG_DIR / f"qualitative_sigma{int(sigma)}.png")
    make_bar_chart(df, sigma, FIG_DIR / f"bar_psnr_sigma{int(sigma)}.png", metric="psnr")
    make_bar_chart(df, sigma, FIG_DIR / f"bar_ssim_sigma{int(sigma)}.png", metric="ssim")
    if (csv := RESULTS_DIR / "metrics.csv").exists():
        full = pd.read_csv(csv)
        if full["sigma"].nunique() >= 2:
            make_psnr_curve(full, FIG_DIR / "psnr_vs_sigma.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sigma", type=float, default=25.0)
    args = p.parse_args()
    run(args.sigma)


if __name__ == "__main__":
    main()
