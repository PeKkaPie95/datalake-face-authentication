"""
Run this after manually downloading and placing datasets.

What it does:
  - Face recognition: splits identities 90% train / 10% val
  - Liveness: splits images 85% train / 15% val for both real and spoof
  - Prints a summary so you can verify everything looks right

Run:
    cd ml
    python prepare_datasets.py
"""

import random
import shutil
from pathlib import Path

random.seed(42)

FACE_TRAIN = Path("datasets/face_recognition/train")
FACE_VAL   = Path("datasets/face_recognition/val")
LIVE_TRAIN = Path("datasets/liveness/train")
LIVE_VAL   = Path("datasets/liveness/val")

VALID_IMG  = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def split_face_recognition():
    print("\n── Face Recognition ──")
    identities = [d for d in FACE_TRAIN.iterdir() if d.is_dir()]
    print(f"  Found {len(identities)} identity folders in train/")

    if len(identities) < 10:
        print("  WARNING: Very few identities found. Check your dataset placement.")
        return

    random.shuffle(identities)
    n_val   = max(100, len(identities) // 10)
    val_ids = identities[:n_val]

    FACE_VAL.mkdir(parents=True, exist_ok=True)
    moved = 0
    for id_dir in val_ids:
        dest = FACE_VAL / id_dir.name
        if not dest.exists():
            shutil.copytree(str(id_dir), str(dest))
            moved += 1

    print(f"  Train identities: {len(identities) - n_val}")
    print(f"  Val identities  : {n_val}  ({moved} newly copied)")


def split_liveness(class_name: str, val_ratio: float = 0.15):
    src  = LIVE_TRAIN / class_name
    val  = LIVE_VAL   / class_name
    val.mkdir(parents=True, exist_ok=True)

    images = [f for f in src.glob("**/*") if f.suffix.lower() in VALID_IMG]
    random.shuffle(images)
    n_val  = max(50, int(len(images) * val_ratio))
    val_imgs = images[:n_val]

    copied = 0
    for img in val_imgs:
        dest = val / img.name
        if not dest.exists():
            shutil.copy2(str(img), str(dest))
            copied += 1

    print(f"  {class_name}: {len(images)} total → {len(images)-n_val} train, {n_val} val ({copied} newly copied)")


def print_summary():
    print("\n══════════════════════════════════════════")
    print("  Dataset Summary")
    print("══════════════════════════════════════════")
    checks = [
        ("face_recognition/train", FACE_TRAIN, "dir"),
        ("face_recognition/val",   FACE_VAL,   "dir"),
        ("liveness/train/real",    LIVE_TRAIN / "real",  "img"),
        ("liveness/train/spoof",   LIVE_TRAIN / "spoof", "img"),
        ("liveness/val/real",      LIVE_VAL   / "real",  "img"),
        ("liveness/val/spoof",     LIVE_VAL   / "spoof", "img"),
    ]
    all_ok = True
    for label, path, kind in checks:
        if not path.exists():
            print(f"  {label:<35} MISSING ✗")
            all_ok = False
            continue
        if kind == "dir":
            count = len([d for d in path.iterdir() if d.is_dir()])
            unit  = "identities"
        else:
            count = len([f for f in path.glob("*") if f.suffix.lower() in VALID_IMG])
            unit  = "images"
        status = "✓" if count > 10 else "⚠ very low"
        print(f"  {label:<35} {count:>6} {unit}  {status}")
        if count < 10:
            all_ok = False

    print("══════════════════════════════════════════")
    if all_ok:
        print("\n  All good! Ready to train.")
        print("  Run: python training\\face_recognition\\train_teacher.py")
    else:
        print("\n  Some datasets are missing or too small.")
        print("  Check placement and re-run this script.")


if __name__ == "__main__":
    print("Preparing datasets...")

    if FACE_TRAIN.exists() and any(FACE_TRAIN.iterdir()):
        split_face_recognition()
    else:
        print("\n── Face Recognition ──")
        print(f"  MISSING: {FACE_TRAIN}")
        print("  Download CASIA-WebFace from Kaggle and extract into this folder.")

    print("\n── Liveness Detection ──")
    for cls in ["real", "spoof"]:
        src = LIVE_TRAIN / cls
        if src.exists() and any(f for f in src.glob("*") if f.suffix.lower() in VALID_IMG):
            split_liveness(cls)
        else:
            print(f"  MISSING: {src}")
            print(f"  Add {cls} images to this folder.")

    print_summary()
