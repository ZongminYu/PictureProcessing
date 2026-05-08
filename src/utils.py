"""I/O, noise, patching utilities."""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True, parents=True)


def get_test_images() -> dict[str, np.ndarray]:
    """Return dict name -> grayscale float image in [0,1]."""
    from skimage import data, color, img_as_float
    samples = {
        "camera": img_as_float(data.camera()),
        "astronaut": color.rgb2gray(img_as_float(data.astronaut())),
        "coffee": color.rgb2gray(img_as_float(data.coffee())),
        "chelsea": color.rgb2gray(img_as_float(data.chelsea())),
        "page": img_as_float(data.page()),
    }
    out = {}
    for k, v in samples.items():
        v = np.asarray(v, dtype=np.float32)
        # Resize to 256x256 for fair, fast comparison
        from skimage.transform import resize
        v = resize(v, (256, 256), anti_aliasing=True).astype(np.float32)
        out[k] = np.clip(v, 0.0, 1.0)
    return out


def add_gaussian_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    """Add Gaussian noise. sigma in 0..255 scale; img in [0,1]."""
    rng = np.random.default_rng(seed)
    noisy = img + rng.normal(0.0, sigma / 255.0, img.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def save_image(arr: np.ndarray, path: Path | str) -> None:
    arr = np.clip(arr, 0.0, 1.0)
    Image.fromarray((arr * 255.0).round().astype(np.uint8)).save(str(path))


def load_gray(path: str) -> np.ndarray:
    from skimage import img_as_float, color
    im = np.array(Image.open(path))
    if im.ndim == 3:
        im = color.rgb2gray(im)
    return img_as_float(im).astype(np.float32)


def random_patches(img: np.ndarray, n: int, size: int, rng: np.random.Generator) -> np.ndarray:
    H, W = img.shape
    patches = np.empty((n, size, size), dtype=np.float32)
    for i in range(n):
        y = rng.integers(0, H - size + 1)
        x = rng.integers(0, W - size + 1)
        patches[i] = img[y:y + size, x:x + size]
    return patches
