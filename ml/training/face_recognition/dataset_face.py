"""
Face Recognition Dataset Loader.

Expects folder structure:
  root/
    person_001/
      img001.jpg
      img002.jpg
    person_002/
      ...

Augmentation tuned for Indian outdoor fieldwork conditions:
  - Harsh noon sunlight (brightness/contrast boost)
  - Deep shadows (severe brightness reduction)
  - Low-light indoor (gamma darkening + noise)
  - Motion blur (field camera shake)
  - JPEG compression artifacts (mid-range phones)

FIXED vs original:
  - CoarseDropout API updated for albumentations 1.4+
    (removed min_holes — now uses num_holes_range instead)
  - RGBShift import confirmed present in albumentations 1.4
"""

import random
from pathlib import Path
from typing import Tuple, List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image


# ── Transforms ────────────────────────────────────────────────────────────────

def get_train_transform() -> A.Compose:
    """Heavy augmentation — simulates Indian outdoor fieldwork conditions."""
    return A.Compose([
        A.Resize(112, 112),

        # Geometric
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                           rotate_limit=15, p=0.5),
        A.Perspective(scale=(0.02, 0.05), p=0.3),

        # Lighting — harsh sunlight / deep shadow / low-light
        A.OneOf([
            # Harsh sunlight: overexposed, washed-out
            A.Compose([
                A.RandomBrightnessContrast(brightness_limit=(0.3, 0.6),
                                           contrast_limit=(0.2, 0.5), p=1.0),
                A.RandomGamma(gamma_limit=(40, 80), p=0.5),
            ]),
            # Deep shadow: very dark face regions
            A.RandomBrightnessContrast(brightness_limit=(-0.5, -0.2),
                                       contrast_limit=(-0.3, 0.0), p=1.0),
            # Low-light indoor: dark + noisy
            A.Compose([
                A.RandomBrightnessContrast(brightness_limit=(-0.6, -0.3), p=1.0),
                A.GaussNoise(var_limit=(30, 80), p=0.8),
            ]),
            # Normal lighting
            A.RandomBrightnessContrast(brightness_limit=(-0.1, 0.1),
                                       contrast_limit=(-0.1, 0.1), p=1.0),
        ], p=0.9),

        # Colour jitter (skin tone variation across Indian demographics)
        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=20,
                              val_shift_limit=15, p=0.4),
        A.RGBShift(r_shift_limit=10, g_shift_limit=8, b_shift_limit=8, p=0.3),

        # Blur / quality degradation (mid-range phone cameras)
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.ImageCompression(quality_lower=60, quality_upper=95, p=1.0),
        ], p=0.4),

        # FIXED: CoarseDropout API for albumentations 1.4+
        # Old: CoarseDropout(max_holes=2, max_height=20, max_width=20, min_holes=1, ...)
        # New: num_holes_range replaces max_holes + min_holes
        A.CoarseDropout(
            num_holes_range=(1, 2),
            hole_height_range=(10, 20),
            hole_width_range=(10, 20),
            fill_value=0,
            p=0.2,
        ),

        # Normalise to [-1, 1] — matches MobileFaceNet expected input range
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])


def get_val_transform() -> A.Compose:
    """Minimal transform — no augmentation for validation."""
    return A.Compose([
        A.Resize(112, 112),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class FaceDataset(Dataset):
    """
    Face recognition dataset.
    Each subfolder of root_dir is one identity.
    Identities with fewer than min_images_per_id images are skipped.
    """

    VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        root_dir: str,
        transform: Optional[A.Compose] = None,
        min_images_per_id: int = 2,
    ):
        self.root_dir  = Path(root_dir)
        self.transform = transform or get_val_transform()

        self.samples: List[Tuple[str, int]] = []
        self.label_to_idx: dict = {}
        self.idx_to_label: dict = {}

        idx     = 0
        skipped = 0

        for person_dir in sorted(self.root_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            images = [
                f for f in person_dir.iterdir()
                if f.suffix.lower() in self.VALID_EXTENSIONS
            ]
            if len(images) < min_images_per_id:
                skipped += 1
                continue
            self.label_to_idx[person_dir.name] = idx
            self.idx_to_label[idx] = person_dir.name
            for img_path in images:
                self.samples.append((str(img_path), idx))
            idx += 1

        self.num_classes = idx
        if skipped:
            print(f"  Skipped {skipped} identities with < {min_images_per_id} images")
        print(f"  {self.num_classes} identities  |  {len(self.samples)} images  [{root_dir}]")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[index]
        img = cv2.imread(img_path)
        if img is None:
            img = np.array(Image.open(img_path).convert("RGB"))
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(image=img)["image"]

        return img, label


# ── DataLoader factory ────────────────────────────────────────────────────────

def get_dataloaders(
    train_dir: str,
    val_dir: str,
    batch_size: int = 64,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, int]:
    """
    Returns (train_loader, val_loader, num_classes).

    batch_size=64 is safe for RTX 3060 12GB with fp16.
    Reduce to 32 if you get CUDA out-of-memory errors.
    num_workers=4 is safe on Windows; increase to 8 if you have 8+ cores.
    """
    train_ds = FaceDataset(train_dir, transform=get_train_transform())
    val_ds   = FaceDataset(val_dir,   transform=get_val_transform())

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,              # avoids single-sample batches (breaks BatchNorm)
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

    return train_loader, val_loader, train_ds.num_classes


if __name__ == "__main__":
    import sys
    root = sys.argv[1] if len(sys.argv) > 1 else "datasets/face_recognition/train"
    ds   = FaceDataset(root, transform=get_train_transform())
    img, lbl = ds[0]
    print(f"Sample tensor shape : {img.shape}")
    print(f"Label               : {lbl}")
    print(f"Pixel range         : [{img.min():.2f}, {img.max():.2f}]  (should be near -1..1)")
