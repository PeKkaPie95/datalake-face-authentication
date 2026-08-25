"""
Augmentation pipeline for liveness detection.

Two purposes:
1. General augmentation — makes the model robust to real-world variation
2. Spoof simulation — synthetically generates spoof-like artifacts
   so the model learns to detect them even with limited spoof training data.

Spoof attack types simulated:
  - Print attack  : moire patterns, ink banding, paper texture
  - Replay attack : screen glare, pixel grid, slight flicker blur
  - Partial spoof : spoof on part of the face (more challenging)
"""

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ── Spoof simulation transforms ───────────────────────────────────────────────

class MoirePattern(A.ImageOnlyTransform):
    """Adds moire-like periodic pattern (simulates printed photo scanned)."""

    def __init__(self, strength=0.08, always_apply=False, p=0.5):
        super().__init__(always_apply, p)
        self.strength = strength

    def apply(self, img, **params):
        h, w = img.shape[:2]
        x = np.arange(w)
        pattern = np.sin(x * 0.3) * self.strength
        pattern = pattern[np.newaxis, :, np.newaxis]
        img = np.clip(img.astype(np.float32) + pattern * 255, 0, 255).astype(np.uint8)
        return img

    def get_transform_init_args_names(self):
        return ("strength",)


class ScreenGlare(A.ImageOnlyTransform):
    """Adds a bright elliptical glare region (simulates screen reflection)."""

    def apply(self, img, **params):
        h, w = img.shape[:2]
        glare = np.zeros_like(img, dtype=np.float32)
        cx    = np.random.randint(w // 4, 3 * w // 4)
        cy    = np.random.randint(h // 4, 3 * h // 4)
        axes  = (np.random.randint(w // 8, w // 4), np.random.randint(h // 8, h // 4))
        cv2.ellipse(glare, (cx, cy), axes, 0, 0, 360, (1, 1, 1), -1)
        glare = cv2.GaussianBlur(glare, (51, 51), 0)
        intensity = np.random.uniform(0.3, 0.7)
        img = np.clip(img.astype(np.float32) + glare * intensity * 255, 0, 255)
        return img.astype(np.uint8)

    def get_transform_init_args_names(self):
        return ()


class PixelGrid(A.ImageOnlyTransform):
    """Overlays a faint pixel grid (simulates low-res screen display)."""

    def apply(self, img, **params):
        h, w = img.shape[:2]
        grid = img.copy().astype(np.float32)
        step = np.random.randint(2, 5)
        grid[::step, :] *= 0.85
        grid[:, ::step] *= 0.85
        return grid.astype(np.uint8)

    def get_transform_init_args_names(self):
        return ()


# ── Augmentation pipelines ────────────────────────────────────────────────────

def get_real_train_transform() -> A.Compose:
    """For real face frames — heavy environmental augmentation."""
    return A.Compose([
        A.Resize(128, 128),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1,
                           rotate_limit=10, p=0.4),

        # Outdoor lighting conditions (Indian fieldwork)
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=(0.3, 0.6),
                                       contrast_limit=(0.2, 0.4), p=1.0),  # sunlight
            A.RandomBrightnessContrast(brightness_limit=(-0.5, -0.2),
                                       contrast_limit=(-0.2, 0.0), p=1.0),  # shadow
            A.Compose([
                A.RandomBrightnessContrast(brightness_limit=(-0.6, -0.3), p=1.0),
                A.GaussNoise(var_limit=(30, 80), p=0.7),                     # low-light
            ]),
            A.RandomBrightnessContrast(brightness_limit=(-0.1, 0.1), p=1.0),
        ], p=0.85),

        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=20,
                              val_shift_limit=15, p=0.4),
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.3),
        A.ImageCompression(quality_lower=70, quality_upper=100, p=0.3),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])


def get_spoof_train_transform() -> A.Compose:
    """
    For spoof frames — adds attack-specific artifacts.
    Applied on top of base augmentation.
    """
    return A.Compose([
        A.Resize(128, 128),
        A.HorizontalFlip(p=0.5),

        # One of three attack types
        A.OneOf([
            # Print attack artefacts
            A.Compose([
                MoirePattern(strength=0.06, p=0.7),
                A.ImageCompression(quality_lower=50, quality_upper=80, p=0.8),
                A.RandomBrightnessContrast(brightness_limit=(-0.1, 0.1),
                                           contrast_limit=(-0.2, 0.1), p=0.6),
                A.GaussNoise(var_limit=(5, 20), p=0.5),
            ]),
            # Replay attack artefacts
            A.Compose([
                ScreenGlare(p=0.6),
                PixelGrid(p=0.5),
                A.GaussianBlur(blur_limit=(3, 5), p=0.4),
                A.RandomBrightnessContrast(brightness_limit=(0.0, 0.3), p=0.5),
            ]),
            # 3D mask / partial — add slight texture noise
            A.Compose([
                A.GaussNoise(var_limit=(10, 30), p=0.8),
                A.ImageCompression(quality_lower=70, quality_upper=90, p=0.5),
                A.RandomBrightnessContrast(brightness_limit=(-0.2, 0.2), p=0.5),
            ]),
        ], p=0.9),

        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])


def get_val_transform() -> A.Compose:
    return A.Compose([
        A.Resize(128, 128),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])
