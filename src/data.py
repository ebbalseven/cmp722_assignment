"""STL-10 dataset caching, subsets, transforms, and DataLoader helpers.

Splits are converted once to uint8 NHWC .npy files and opened with mmap inside workers
to avoid duplicating the ~2.7 GB unlabeled array across processes on Windows.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms as T

CLASSES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
NUM_CLASSES = len(CLASSES)
SPLITS = ("train", "test", "unlabeled")

# ImageNet normalization stats (used for all models)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def cache_dir(root: str | Path, fake: bool = False) -> Path:
    return Path(root) / ("fake_stl10_npy" if fake else "stl10_npy")


def prepare_data(root: str | Path, fake: bool = False) -> Path:
    """Download STL-10 if needed and create memory-mapped .npy caches."""
    cache = cache_dir(root, fake)
    if all((cache / f"{s}_x.npy").exists() and (cache / f"{s}_y.npy").exists() for s in SPLITS):
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    if fake:
        _make_fake_stl10(cache)
        return cache

    from torchvision.datasets import STL10

    for split in SPLITS:
        print(f"[data] loading STL-10 '{split}' split (downloads ~2.6 GB on first run)...", flush=True)
        ds = STL10(str(root), split=split, download=True)
        x = ds.data  # (N, 3, 96, 96) uint8
        n = x.shape[0]
        labels = np.full(n, -1) if split == "unlabeled" else np.asarray(ds.labels)
        tmp = cache / f"{split}_x.tmp.npy"
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, x.shape[2], x.shape[3], 3))
        for i in range(0, n, 5000):
            out[i:i + 5000] = x[i:i + 5000].transpose(0, 2, 3, 1)
        out.flush()
        del out, x, ds
        os.replace(tmp, cache / f"{split}_x.npy")
        np.save(cache / f"{split}_y.npy", labels.astype(np.int64))
        print(f"[data] cached {split}: {n} images", flush=True)
    return cache


def _make_fake_stl10(cache: Path, n_unlabeled: int = 600, n_train: int = 200, n_test: int = 200,
                     size: int = 96, seed: int = 0) -> None:
    """Synthetic dataset matching STL-10 shapes for quick smoke tests."""
    rng = np.random.default_rng(seed)
    palette = rng.uniform(0.2, 1.0, size=(NUM_CLASSES, 3))
    yy, xx = np.mgrid[0:size, 0:size] / size

    def render(labels):
        out = np.empty((len(labels), size, size, 3), np.uint8)
        for i, c in enumerate(labels):
            theta = np.pi * c / NUM_CLASSES + rng.normal(0, 0.05)
            freq = 3 + (c % 5) * 2
            s = 0.5 + 0.5 * np.sin(2 * np.pi * freq * (xx * np.cos(theta) + yy * np.sin(theta))
                                   + rng.uniform(0, 2 * np.pi))
            img = s[..., None] * palette[c] + (1 - s[..., None]) * (1 - palette[c]) * 0.3
            img = img + rng.normal(0, 0.12, img.shape)
            out[i] = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        return out

    for split, n in (("train", n_train), ("test", n_test), ("unlabeled", n_unlabeled)):
        y = np.repeat(np.arange(NUM_CLASSES), n // NUM_CLASSES)
        np.save(cache / f"{split}_x.npy", render(y))
        np.save(cache / f"{split}_y.npy", y if split != "unlabeled" else np.full(len(y), -1))


class NpyImageDataset(Dataset):
    """Lazily memory-mapped dataset backed by uint8 NHWC .npy files."""

    def __init__(self, cache: Path, split: str, indices=None, transform=None, use_labels: bool = True):
        self.x_path = str(Path(cache) / f"{split}_x.npy")
        n = np.load(self.x_path, mmap_mode="r").shape[0]
        self.indices = np.arange(n) if indices is None else np.asarray(indices, dtype=np.int64)
        y = np.load(Path(cache) / f"{split}_y.npy")
        self.labels = y[self.indices] if use_labels else np.full(len(self.indices), -1, dtype=np.int64)
        self.transform = transform
        self._x = None

    @property
    def x(self):
        if self._x is None:
            self._x = np.load(self.x_path, mmap_mode="r")
        return self._x

    def __getstate__(self):
        # keep memmap out of pickled worker state
        state = self.__dict__.copy()
        state["_x"] = None
        return state

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img = Image.fromarray(np.asarray(self.x[self.indices[i]]))
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[i])


def balanced_subset(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Return a class-balanced random subset of indices for a given (fraction, seed)."""
    if fraction >= 1.0:
        return np.arange(len(labels))
    rng = np.random.default_rng(10_000 + seed)
    idx = []
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        k = max(1, int(round(fraction * len(members))))
        idx.append(rng.choice(members, size=k, replace=False))
    return np.sort(np.concatenate(idx))


def labeled_train_set(cache: Path, fraction: float, seed: int, transform) -> NpyImageDataset:
    y = np.load(Path(cache) / "train_y.npy")
    return NpyImageDataset(cache, "train", balanced_subset(y, fraction, seed), transform)


def pretrain_set(cache: Path, transform, max_images: int | None = None) -> Dataset:
    """Combine unlabeled and train splits without labels for SSL pretraining."""
    parts = [NpyImageDataset(cache, "unlabeled", transform=transform, use_labels=False),
             NpyImageDataset(cache, "train", transform=transform, use_labels=False)]
    ds = ConcatDataset(parts)
    if max_images is not None and max_images < len(ds):
        ds = torch.utils.data.Subset(ds, np.random.default_rng(0).permutation(len(ds))[:max_images])
    return ds


def _resize(size: int):
    return [] if size == 96 else [T.Resize(size)]


def simclr_transform(size: int = 96):
    """SimCLR augmentations (Chen et al., 2020) adjusted for 96x96 images."""
    blur_k = int(0.1 * size) // 2 * 2 + 1
    return T.Compose(_resize(size) + [
        T.RandomResizedCrop(size, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(kernel_size=blur_k, sigma=(0.1, 2.0))], p=0.5),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def supervised_train_transform(size: int = 96):
    """Augmentation used across all supervised and fine-tuning runs."""
    return T.Compose(_resize(size) + [
        T.RandomCrop(size, padding=size // 8, padding_mode="reflect"),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def eval_transform(size: int = 96):
    return T.Compose(_resize(size) + [T.ToTensor(), T.Normalize(MEAN, STD)])


class TwoViews:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, img):
        return self.transform(img), self.transform(img)


def make_loader(ds: Dataset, batch_size: int, train: bool, workers: int, device: torch.device,
                drop_last: bool | None = None) -> DataLoader:
    if drop_last is None:
        # prevent a final batch of size 1, which breaks BatchNorm in train mode
        drop_last = train and len(ds) % batch_size == 1
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        drop_last=drop_last,
        persistent_workers=train and workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )


def infinite(loader: DataLoader):
    while True:
        yield from loader
