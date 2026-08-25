"""
Liveness Dataset Loader.

Expects:
  root/
    real/    ← genuine face images/frames   (label = 1)
    spoof/   ← printed/screen/mask frames   (label = 0)

Applies separate augmentation pipelines to real vs spoof samples
so spoof-specific artefacts are added only to spoof images.
"""

import os
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A

from augmentation import (
    get_real_train_transform,
    get_spoof_train_transform,
    get_val_transform,
)


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABELS           = {"spoof": 0, "real": 1}


class LivenessDataset(Dataset):
    """
    Liveness binary classification dataset.
    Class 0 = spoof, Class 1 = real.
    """

    def __init__(
        self,
        root_dir: str,
        is_train: bool = True,
    ):
        self.root_dir = Path(root_dir)
        self.is_train = is_train

        self.real_transform  = get_real_train_transform()  if is_train else get_val_transform()
        self.spoof_transform = get_spoof_train_transform() if is_train else get_val_transform()

        self.samples: List[Tuple[str, int]] = []

        for class_name, label in LABELS.items():
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(
                    f"Expected '{class_name}/' subfolder in {root_dir}. "
                    f"See README_DATASETS.md for the required structure."
                )
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() in VALID_EXTENSIONS:
                    self.samples.append((str(img_path), label))

        real_count  = sum(1 for _, l in self.samples if l == 1)
        spoof_count = sum(1 for _, l in self.samples if l == 0)
        print(
            f"  LivenessDataset [{root_dir}]  "
            f"real={real_count}  spoof={spoof_count}  total={len(self.samples)}"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((128, 128, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Apply class-specific transform
        transform = self.real_transform if label == 1 else self.spoof_transform
        img = transform(image=img)["image"]

        return img, label

    def get_class_weights(self) -> List[float]:
        """
        Returns per-sample weights for WeightedRandomSampler.
        Balances real and spoof regardless of dataset imbalance.
        """
        label_counts = {0: 0, 1: 0}
        for _, l in self.samples:
            label_counts[l] += 1
        weight_per_class = {l: 1.0 / c for l, c in label_counts.items() if c > 0}
        return [weight_per_class[l] for _, l in self.samples]


def get_dataloaders(
    train_dir: str,
    val_dir: str,
    batch_size: int = 128,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    """
    Returns (train_loader, val_loader).

    Uses WeightedRandomSampler to handle real/spoof class imbalance.
    batch_size=128 is safe for 6 GB VRAM with fp16.
    """
    train_ds = LivenessDataset(train_dir, is_train=True)
    val_ds   = LivenessDataset(val_dir,   is_train=False)

    # Balanced sampler — prevents the model learning to always predict majority class
    weights = train_ds.get_class_weights()
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    return train_loader, val_loader
