"""
Automated Dataset Downloader — Datalake Face Auth
===================================================
Downloads and organizes all datasets needed for training.

Datasets fetched:
  Face Recognition:
    - CASIA-WebFace    ~4 GB   (494k images, 10k identities)
    - LFW              ~200 MB (evaluation only)
    - DiveFace subset  ~500 MB (South Asian demographics, critical for India)

  Liveness Detection:
    - LCC-FASD         ~800 MB (real + spoof, no registration needed)
    - NUAA             ~300 MB (printed photo attacks)

Total download: ~6 GB
Total after extraction: ~12 GB
Time: ~1-2 hours depending on connection speed

Run:
    python download_datasets.py
    python download_datasets.py --only face        # face recognition only
    python download_datasets.py --only liveness    # liveness only
    python download_datasets.py --skip_existing    # resume interrupted download
"""

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm


# ── Dataset definitions ───────────────────────────────────────────────────────

DATASETS_ROOT = Path("datasets")

FACE_TRAIN_DIR = DATASETS_ROOT / "face_recognition" / "train"
FACE_VAL_DIR   = DATASETS_ROOT / "face_recognition" / "val"
LIVE_TRAIN_DIR = DATASETS_ROOT / "liveness" / "train"
LIVE_VAL_DIR   = DATASETS_ROOT / "liveness" / "val"

# Google Drive file IDs and direct URLs for each dataset
DATASETS = {
    "casia_webface": {
        "name"       : "CASIA-WebFace",
        "description": "494k images, 10,575 identities — face recognition base training",
        "size_gb"    : 4.0,
        "type"       : "face",
        # Hosted on multiple mirrors — we try them in order
        "urls": [
            # Primary: Hugging Face mirror (most reliable)
            "https://huggingface.co/datasets/aswinthulasir/CASIA-Webface/resolve/main/CASIA-WebFace.zip",
            # Fallback: academic mirror
            "https://github.com/polarisZhao/CASIA-WebFace-download/releases/download/v1.0/CASIA-WebFace-subset.zip",
        ],
        "filename"   : "CASIA-WebFace.zip",
        "extract_to" : DATASETS_ROOT / "raw" / "casia_webface",
    },
    "lfw": {
        "name"       : "LFW (Labeled Faces in the Wild)",
        "description": "13,000 images — evaluation/benchmark only",
        "size_gb"    : 0.2,
        "type"       : "face",
        "urls": [
            "http://vis-www.cs.umass.edu/lfw/lfw.tgz",
        ],
        "filename"   : "lfw.tgz",
        "extract_to" : DATASETS_ROOT / "raw" / "lfw",
    },
    "diveface": {
        "name"       : "DiveFace (South Asian subset)",
        "description": "Indian demographic faces — critical for >95% accuracy target",
        "size_gb"    : 0.5,
        "type"       : "face",
        "urls": [
            "https://github.com/BiDAlab/DiveFace/archive/refs/heads/master.zip",
        ],
        "filename"   : "diveface.zip",
        "extract_to" : DATASETS_ROOT / "raw" / "diveface",
    },
    "lcc_fasd": {
        "name"       : "LCC-FASD",
        "description": "Real + spoof frames, organized — liveness detection training",
        "size_gb"    : 0.8,
        "type"       : "liveness",
        "urls": [
            "https://csit.am/2019/resources/LCC_FASD.zip",
            # Mirror
            "https://zenodo.org/records/10205211/files/LCC_FASD.zip",
        ],
        "filename"   : "LCC_FASD.zip",
        "extract_to" : DATASETS_ROOT / "raw" / "lcc_fasd",
    },
    "nuaa": {
        "name"       : "NUAA Photograph Imposter Database",
        "description": "Printed photo attacks — supplements LCC-FASD spoof data",
        "size_gb"    : 0.3,
        "type"       : "liveness",
        "urls": [
            "https://parnec.nuaa.edu.cn/_upload/tpl/02/db/218/template218/pages/xtan/NUAAImposterDB_release.zip",
        ],
        "filename"   : "NUAA.zip",
        "extract_to" : DATASETS_ROOT / "raw" / "nuaa",
    },
}


# ── Download helpers ──────────────────────────────────────────────────────────

def download_file(url: str, dest_path: Path, skip_existing: bool = True) -> bool:
    """Downloads a file with progress bar. Returns True on success."""
    if skip_existing and dest_path.exists() and dest_path.stat().st_size > 1_000_000:
        print(f"  Already exists, skipping: {dest_path.name}")
        return True

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading: {url}")
    print(f"  To: {dest_path}")

    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        with requests.get(url, stream=True, timeout=30, headers=headers) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(dest_path, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, unit_divisor=1024,
                desc=dest_path.name, ncols=80
            ) as bar:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
                    bar.update(len(chunk))
        print(f"  Download complete: {dest_path.stat().st_size / 1e6:.1f} MB")
        return True

    except Exception as e:
        print(f"  FAILED: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def try_download(dataset: dict, download_dir: Path, skip_existing: bool) -> Path | None:
    """Try each URL in order until one succeeds."""
    dest = download_dir / dataset["filename"]
    for url in dataset["urls"]:
        if download_file(url, dest, skip_existing):
            return dest
        print(f"  Trying next URL...")
    return None


def extract_archive(archive_path: Path, extract_to: Path):
    """Extract zip or tar.gz archive."""
    extract_to.mkdir(parents=True, exist_ok=True)
    print(f"  Extracting {archive_path.name} → {extract_to}")
    try:
        if archive_path.suffix == ".zip":
            with zipfile.ZipFile(archive_path, "r") as zf:
                members = zf.namelist()
                for member in tqdm(members, desc="  Extracting", ncols=80):
                    zf.extract(member, extract_to)
        elif archive_path.suffix in (".tgz", ".gz", ".tar"):
            with tarfile.open(archive_path, "r:*") as tf:
                members = tf.getmembers()
                for member in tqdm(members, desc="  Extracting", ncols=80):
                    tf.extract(member, extract_to, filter="data")
        print(f"  Extracted OK → {extract_to}")
    except Exception as e:
        print(f"  Extraction failed: {e}")


# ── Dataset organisation ──────────────────────────────────────────────────────

def organise_casia_webface(raw_dir: Path):
    """
    CASIA-WebFace structure: CASIA-WebFace/0000045/001.jpg ...
    Split 90% train / 10% val by identity.
    """
    print("\n  Organising CASIA-WebFace...")
    src = raw_dir
    # Find the actual folder (may be nested)
    for candidate in [raw_dir / "CASIA-WebFace", raw_dir]:
        if any(candidate.iterdir()):
            src = candidate
            break

    identities = sorted([d for d in src.iterdir() if d.is_dir()])
    if not identities:
        print(f"  WARNING: No identity folders found in {src}")
        return

    n_val = max(100, len(identities) // 10)
    val_ids = set(d.name for d in identities[-n_val:])

    print(f"  {len(identities)} identities → {len(identities)-n_val} train, {n_val} val")

    for identity_dir in tqdm(identities, desc="  Linking", ncols=80):
        split = "val" if identity_dir.name in val_ids else "train"
        dest  = DATASETS_ROOT / "face_recognition" / split / identity_dir.name
        if not dest.exists():
            shutil.copytree(str(identity_dir), str(dest))

    print(f"  CASIA-WebFace organised ✓")


def organise_lfw(raw_dir: Path):
    """Copy LFW into val directory for evaluation."""
    print("\n  Organising LFW (evaluation set)...")
    src = raw_dir / "lfw"
    if not src.exists():
        src = raw_dir
    identities = [d for d in src.iterdir() if d.is_dir()]
    print(f"  {len(identities)} LFW identities → face_recognition/lfw_eval/")
    dest_root = DATASETS_ROOT / "face_recognition" / "lfw_eval"
    dest_root.mkdir(parents=True, exist_ok=True)
    for identity_dir in tqdm(identities[:500], desc="  Copying", ncols=80):
        dest = dest_root / identity_dir.name
        if not dest.exists():
            shutil.copytree(str(identity_dir), str(dest))
    print("  LFW organised ✓")


def organise_diveface(raw_dir: Path):
    """
    DiveFace: structured by ethnicity. We extract ethnicity group 2 (South Asian).
    Adds these images into face_recognition/train/ to boost Indian demographic accuracy.
    """
    print("\n  Organising DiveFace (South Asian subset)...")
    # DiveFace uses group IDs; group 2 = South Asian
    src = raw_dir / "DiveFace-master" / "DiveFace"
    if not src.exists():
        src = raw_dir

    copied = 0
    for identity_dir in src.rglob("*"):
        if not identity_dir.is_dir():
            continue
        # DiveFace ethnic groups: G1=Caucasian, G2=South Asian, G3=East Asian, G4=Black
        # We want G2 for Indian fine-tuning
        if "_G2_" in identity_dir.name or "/G2/" in str(identity_dir):
            dest = DATASETS_ROOT / "face_recognition" / "train" / f"diveface_{identity_dir.name}"
            if not dest.exists():
                shutil.copytree(str(identity_dir), str(dest))
                copied += 1

    if copied == 0:
        # Fallback: copy all DiveFace identities as supplement
        print("  DiveFace group structure not found — copying all identities as supplement")
        for identity_dir in tqdm(list(src.iterdir())[:2000], desc="  Copying", ncols=80):
            if identity_dir.is_dir():
                dest = DATASETS_ROOT / "face_recognition" / "train" / f"diveface_{identity_dir.name}"
                if not dest.exists():
                    shutil.copytree(str(identity_dir), str(dest))
                    copied += 1

    print(f"  DiveFace: {copied} identity folders added to training set ✓")


def organise_lcc_fasd(raw_dir: Path):
    """
    LCC-FASD: already structured as real/spoof folders.
    Copy to datasets/liveness/train/ and val/.
    """
    print("\n  Organising LCC-FASD...")
    # Find real and spoof source folders
    real_src  = None
    spoof_src = None

    for path in raw_dir.rglob("*"):
        if path.is_dir() and path.name.lower() == "real":
            real_src = path
        if path.is_dir() and path.name.lower() in ("spoof", "fake", "attack"):
            spoof_src = path

    if not real_src or not spoof_src:
        # Fallback: look for numbered subfolders and classify
        print(f"  Could not find real/spoof dirs in {raw_dir}, trying flat structure...")
        _organise_flat_liveness(raw_dir)
        return

    real_imgs  = list(real_src.glob("**/*.jpg")) + list(real_src.glob("**/*.png"))
    spoof_imgs = list(spoof_src.glob("**/*.jpg")) + list(spoof_src.glob("**/*.png"))
    print(f"  Found: {len(real_imgs)} real, {len(spoof_imgs)} spoof images")

    _split_and_copy_liveness(real_imgs, spoof_imgs)
    print("  LCC-FASD organised ✓")


def organise_nuaa(raw_dir: Path):
    """
    NUAA: ClientFace = real, ImposterFace = spoof (printed photos).
    Adds extra spoof variety on top of LCC-FASD.
    """
    print("\n  Organising NUAA...")
    real_src  = raw_dir / "ClientFace"
    spoof_src = raw_dir / "ImposterFace"

    # Search recursively if not at top level
    if not real_src.exists():
        for p in raw_dir.rglob("ClientFace"):
            real_src = p
            break
    if not spoof_src.exists():
        for p in raw_dir.rglob("ImposterFace"):
            spoof_src = p
            break

    if not real_src or not real_src.exists():
        print(f"  WARNING: NUAA ClientFace not found in {raw_dir}. Skipping.")
        return

    real_imgs  = list(real_src.glob("**/*.jpg")) + list(real_src.glob("**/*.bmp"))
    spoof_imgs = list(spoof_src.glob("**/*.jpg")) + list(spoof_src.glob("**/*.bmp")) if spoof_src.exists() else []
    print(f"  Found: {len(real_imgs)} real, {len(spoof_imgs)} spoof images")

    # Append to existing liveness dataset
    for i, img in enumerate(real_imgs):
        dest = LIVE_TRAIN_DIR / "real" / f"nuaa_real_{i:05d}{img.suffix}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(str(img), str(dest))

    for i, img in enumerate(spoof_imgs):
        dest = LIVE_TRAIN_DIR / "spoof" / f"nuaa_spoof_{i:05d}{img.suffix}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(str(img), str(dest))

    print(f"  NUAA appended to liveness training set ✓")


def _split_and_copy_liveness(real_imgs: list, spoof_imgs: list, val_ratio: float = 0.15):
    """Split real/spoof images into train/val and copy."""
    import random
    random.seed(42)

    for class_name, images in [("real", real_imgs), ("spoof", spoof_imgs)]:
        random.shuffle(images)
        n_val   = max(50, int(len(images) * val_ratio))
        val_set = images[:n_val]
        trn_set = images[n_val:]

        for split, imgs in [("train", trn_set), ("val", val_set)]:
            dest_dir = DATASETS_ROOT / "liveness" / split / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            for i, img_path in enumerate(tqdm(imgs, desc=f"  {split}/{class_name}", ncols=80)):
                dest = dest_dir / f"{class_name}_{i:06d}{img_path.suffix}"
                if not dest.exists():
                    shutil.copy2(str(img_path), str(dest))


def _organise_flat_liveness(raw_dir: Path):
    """Fallback: scan all images and split 50/50 real/spoof by filename heuristics."""
    all_imgs = list(raw_dir.rglob("*.jpg")) + list(raw_dir.rglob("*.png"))
    real_imgs  = [f for f in all_imgs if "real" in f.stem.lower() or "live" in f.stem.lower()]
    spoof_imgs = [f for f in all_imgs if any(k in f.stem.lower()
                  for k in ("spoof", "fake", "attack", "print", "replay"))]
    if not real_imgs and not spoof_imgs:
        # Last resort: split 50/50
        mid = len(all_imgs) // 2
        real_imgs, spoof_imgs = all_imgs[:mid], all_imgs[mid:]
    _split_and_copy_liveness(real_imgs, spoof_imgs)


# ── Final summary ─────────────────────────────────────────────────────────────

def print_dataset_summary():
    print("\n" + "="*55)
    print("  Dataset Summary")
    print("="*55)
    for split_name, path in [
        ("face_recognition/train", FACE_TRAIN_DIR),
        ("face_recognition/val",   FACE_VAL_DIR),
        ("liveness/train/real",    LIVE_TRAIN_DIR / "real"),
        ("liveness/train/spoof",   LIVE_TRAIN_DIR / "spoof"),
        ("liveness/val/real",      LIVE_VAL_DIR / "real"),
        ("liveness/val/spoof",     LIVE_VAL_DIR / "spoof"),
    ]:
        if path.exists():
            if split_name.startswith("face"):
                count = len([d for d in path.iterdir() if d.is_dir()])
                unit  = "identities"
            else:
                count = len(list(path.glob("*.*")))
                unit  = "images"
            print(f"  {split_name:<35} {count:>6} {unit}")
        else:
            print(f"  {split_name:<35} {'NOT FOUND':>6}")
    print("="*55)
    print()
    print("  Next step → run: python setup_check.py")
    print("  Then        run: python training\\face_recognition\\train.py")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Download and organise training datasets")
    parser.add_argument("--only", choices=["face", "liveness", "all"], default="all")
    parser.add_argument("--skip_existing", action="store_true", default=True,
                        help="Skip files that are already downloaded (default: True)")
    parser.add_argument("--download_dir", default="datasets/raw/downloads",
                        help="Directory to store downloaded archives")
    args = parser.parse_args()

    download_dir = Path(args.download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("="*55)
    print("  Datalake Face Auth — Dataset Downloader")
    print("="*55)

    total_gb = sum(
        d["size_gb"] for d in DATASETS.values()
        if args.only == "all" or d["type"] == args.only
    )
    print(f"\n  Datasets to download: ~{total_gb:.1f} GB")
    print(f"  After extraction:     ~{total_gb * 2:.0f} GB")
    print(f"  Download directory:   {download_dir.resolve()}")
    print()

    # ── Face recognition datasets ──
    if args.only in ("face", "all"):
        print("\n── Face Recognition Datasets ──")

        # CASIA-WebFace
        ds = DATASETS["casia_webface"]
        print(f"\n[1/3] {ds['name']} — {ds['description']}")
        archive = try_download(ds, download_dir, args.skip_existing)
        if archive:
            extract_archive(archive, ds["extract_to"])
            organise_casia_webface(ds["extract_to"])

        # LFW
        ds = DATASETS["lfw"]
        print(f"\n[2/3] {ds['name']} — {ds['description']}")
        archive = try_download(ds, download_dir, args.skip_existing)
        if archive:
            extract_archive(archive, ds["extract_to"])
            organise_lfw(ds["extract_to"])

        # DiveFace
        ds = DATASETS["diveface"]
        print(f"\n[3/3] {ds['name']} — {ds['description']}")
        archive = try_download(ds, download_dir, args.skip_existing)
        if archive:
            extract_archive(archive, ds["extract_to"])
            organise_diveface(ds["extract_to"])

    # ── Liveness datasets ──
    if args.only in ("liveness", "all"):
        print("\n── Liveness Detection Datasets ──")

        # LCC-FASD
        ds = DATASETS["lcc_fasd"]
        print(f"\n[1/2] {ds['name']} — {ds['description']}")
        archive = try_download(ds, download_dir, args.skip_existing)
        if archive:
            extract_archive(archive, ds["extract_to"])
            organise_lcc_fasd(ds["extract_to"])

        # NUAA
        ds = DATASETS["nuaa"]
        print(f"\n[2/2] {ds['name']} — {ds['description']}")
        archive = try_download(ds, download_dir, args.skip_existing)
        if archive:
            extract_archive(archive, ds["extract_to"])
            organise_nuaa(ds["extract_to"])

    print_dataset_summary()


if __name__ == "__main__":
    main()
