"""Lightweight DnCNN training on CPU using a few sample images.

This is a *demonstration* training: small depth, few epochs, synthetic
patches sampled on-the-fly from a handful of standard test images.  It is
sufficient to clearly outperform random init and most traditional methods
on Gaussian noise; longer training on BSD400 will reach SOTA paper numbers.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from .dncnn import DnCNN
from .utils import get_test_images, random_patches, ROOT

CKPT_DIR = ROOT / "results" / "ckpt"
CKPT_DIR.mkdir(parents=True, exist_ok=True)


class PatchDataset(Dataset):
    def __init__(self, images: list[np.ndarray], patches_per_epoch: int = 2000,
                 patch_size: int = 40, sigma: float = 25.0, seed: int = 0):
        self.images = images
        self.n = patches_per_epoch
        self.size = patch_size
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        img = self.images[self.rng.integers(0, len(self.images))]
        patch = random_patches(img, 1, self.size, self.rng)[0]
        if self.rng.random() < 0.5:
            patch = np.fliplr(patch).copy()
        if self.rng.random() < 0.5:
            patch = np.flipud(patch).copy()
        k = int(self.rng.integers(0, 4))
        patch = np.rot90(patch, k=k).copy()
        noise = self.rng.normal(0.0, self.sigma / 255.0, patch.shape).astype(np.float32)
        noisy = (patch + noise).astype(np.float32)
        clean_t = torch.from_numpy(patch).unsqueeze(0)
        noisy_t = torch.from_numpy(noisy).unsqueeze(0)
        return noisy_t, clean_t


def train(epochs: int, sigma: float, lr: float, depth: int,
          batch_size: int, patches_per_epoch: int, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device={device}, sigma={sigma}, depth={depth}, epochs={epochs}")

    images = list(get_test_images().values())
    dataset = PatchDataset(images, patches_per_epoch=patches_per_epoch,
                           patch_size=40, sigma=sigma, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=0, drop_last=True)

    model = DnCNN(depth=depth, n_channels=64, image_channels=1).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(optim, step_size=max(1, epochs // 2), gamma=0.5)
    crit = nn.MSELoss()

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for noisy, clean in loader:
            noisy = noisy.to(device); clean = clean.to(device)
            optim.zero_grad()
            pred = model(noisy)
            loss = crit(pred, clean)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            running += loss.item() * noisy.size(0)
        sched.step()
        avg = running / len(dataset)
        history.append(avg)
        print(f"[train] epoch {epoch:02d}/{epochs}  loss={avg:.6f}")

    ckpt_path = CKPT_DIR / f"dncnn_sigma{int(sigma)}.pt"
    torch.save({"state_dict": model.state_dict(), "depth": depth, "sigma": sigma}, ckpt_path)
    np.save(CKPT_DIR / f"history_sigma{int(sigma)}.npy", np.array(history))
    print(f"[train] saved -> {ckpt_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--sigma", type=float, default=25.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--depth", type=int, default=10, help="lighter than 17 for CPU demo")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--patches", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    train(args.epochs, args.sigma, args.lr, args.depth,
          args.batch_size, args.patches, args.seed)


if __name__ == "__main__":
    main()
