"""Traditional denoising baselines."""
from __future__ import annotations
import numpy as np


def mean_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    from scipy.ndimage import uniform_filter
    return uniform_filter(img, size=ksize).astype(np.float32)


def gaussian_filter(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter as _g
    return _g(img, sigma=sigma).astype(np.float32)


def median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    from scipy.ndimage import median_filter as _m
    return _m(img, size=ksize).astype(np.float32)


def bilateral_filter(img: np.ndarray, d: int = 7, sigma_color: float = 0.1,
                     sigma_space: float = 5.0) -> np.ndarray:
    import cv2
    out = cv2.bilateralFilter(img.astype(np.float32), d=d,
                              sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return out.astype(np.float32)


def nlm_filter(img: np.ndarray, sigma: float) -> np.ndarray:
    """Non-local means with sigma estimated from noise level."""
    from skimage.restoration import denoise_nl_means, estimate_sigma
    s = sigma / 255.0
    out = denoise_nl_means(img, h=0.8 * s, sigma=s,
                           fast_mode=True, patch_size=5, patch_distance=6)
    return out.astype(np.float32)


def wavelet_filter(img: np.ndarray, sigma: float) -> np.ndarray:
    from skimage.restoration import denoise_wavelet
    out = denoise_wavelet(img, sigma=sigma / 255.0, wavelet="db1",
                          mode="soft", rescale_sigma=True)
    return out.astype(np.float32)


METHODS = {
    "Mean(3x3)": lambda im, sigma: mean_filter(im, 3),
    "Gaussian(σ=1)": lambda im, sigma: gaussian_filter(im, 1.0),
    "Median(3x3)": lambda im, sigma: median_filter(im, 3),
    "Bilateral": lambda im, sigma: bilateral_filter(im, 7, max(0.05, sigma / 255.0 * 1.5), 5.0),
    "NLM": lambda im, sigma: nlm_filter(im, sigma),
    "Wavelet": lambda im, sigma: wavelet_filter(im, sigma),
}
