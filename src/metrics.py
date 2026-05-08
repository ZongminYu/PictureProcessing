"""Image quality metrics."""
from __future__ import annotations
import numpy as np


def psnr(ref: np.ndarray, test: np.ndarray, data_range: float = 1.0) -> float:
    ref = ref.astype(np.float64)
    test = test.astype(np.float64)
    mse = float(np.mean((ref - test) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * np.log10((data_range ** 2) / mse)


def ssim(ref: np.ndarray, test: np.ndarray, data_range: float = 1.0) -> float:
    from skimage.metrics import structural_similarity as _ssim
    return float(_ssim(ref, test, data_range=data_range))
