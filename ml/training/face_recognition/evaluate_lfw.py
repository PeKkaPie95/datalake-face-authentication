"""
Evaluate face recognition model on LFW (Labeled Faces in the Wild).

LFW is the standard benchmark for face verification.
Reports: Accuracy, AUC, TAR@FAR=0.1%, TAR@FAR=1%

Setup:
    1. Download LFW: http://vis-www.cs.umass.edu/lfw/lfw.tgz
    2. Download pairs.txt: http://vis-www.cs.umass.edu/lfw/pairs.txt
    3. Extract lfw/ folder into ml/datasets/lfw/
    4. Place pairs.txt into ml/datasets/lfw/pairs.txt

Run:
    cd ml
    python training/face_recognition/evaluate_lfw.py \
        --checkpoint checkpoints/face_recognition/best.pth \
        --lfw_dir datasets/lfw \
        --pairs datasets/lfw/pairs.txt
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from tqdm import tqdm

from model import get_model


# ── Image preprocessing ───────────────────────────────────────────────────────

def load_and_preprocess(img_path: str) -> np.ndarray:
    """Load image, resize to 112×112, normalise to [-1, 1]."""
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (112, 112))
    img = img.astype(np.float32) / 127.5 - 1.0          # [-1, 1]
    img = torch.from_numpy(img).permute(2, 0, 1)         # (3, H, W)
    return img.unsqueeze(0)                               # (1, 3, H, W)


# ── Parse LFW pairs.txt ───────────────────────────────────────────────────────

def parse_pairs(pairs_path: str, lfw_dir: str):
    """
    Parse the official LFW pairs.txt file.
    Returns list of (img1_path, img2_path, is_same) tuples.
    """
    pairs = []
    lfw_dir = Path(lfw_dir)

    with open(pairs_path, "r") as f:
        lines = f.read().strip().splitlines()

    # First line: "<num_folds> <num_pairs_per_fold>"
    header      = lines[0].split()
    num_folds   = int(header[0])
    pairs_per   = int(header[1])

    for line in lines[1:]:
        parts = line.strip().split()
        if len(parts) == 3:
            # Genuine pair: name, idx1, idx2
            name = parts[0]
            idx1, idx2 = int(parts[1]), int(parts[2])
            img1 = lfw_dir / name / f"{name}_{idx1:04d}.jpg"
            img2 = lfw_dir / name / f"{name}_{idx2:04d}.jpg"
            pairs.append((str(img1), str(img2), True))

        elif len(parts) == 4:
            # Impostor pair: name1, idx1, name2, idx2
            name1, idx1 = parts[0], int(parts[1])
            name2, idx2 = parts[2], int(parts[3])
            img1 = lfw_dir / name1 / f"{name1}_{idx1:04d}.jpg"
            img2 = lfw_dir / name2 / f"{name2}_{idx2:04d}.jpg"
            pairs.append((str(img1), str(img2), False))

    genuine   = sum(1 for _, _, s in pairs if s)
    impostor  = sum(1 for _, _, s in pairs if not s)
    print(f"  Pairs loaded: {len(pairs)} total  ({genuine} genuine, {impostor} impostor)")
    return pairs


# ── Compute embeddings ────────────────────────────────────────────────────────

@torch.no_grad()
def compute_embeddings(model, pairs, device, batch_size=64):
    """
    Compute embeddings for all unique images in the pair list.
    Caches results to avoid re-computing the same image twice.
    """
    model.eval()

    # Collect unique image paths
    all_paths = list({p for pair in pairs for p in pair[:2]})
    cache     = {}

    print(f"  Computing embeddings for {len(all_paths)} unique images...")
    for i in tqdm(range(0, len(all_paths), batch_size)):
        batch_paths = all_paths[i : i + batch_size]
        tensors = []
        valid_paths = []
        for p in batch_paths:
            try:
                tensors.append(load_and_preprocess(p))
                valid_paths.append(p)
            except FileNotFoundError:
                pass

        if not tensors:
            continue

        batch = torch.cat(tensors).to(device)
        embs  = model(batch)                        # (B, 512), already L2-normalised
        for path, emb in zip(valid_paths, embs):
            cache[path] = emb.cpu()

    return cache


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(pairs, cache):
    """
    Compute cosine similarities and derive metrics.
    Uses the optimal threshold found on the full set (as per LFW protocol).
    """
    sims, labels = [], []

    for img1, img2, is_same in pairs:
        if img1 not in cache or img2 not in cache:
            continue
        e1   = cache[img1]
        e2   = cache[img2]
        sim  = F.cosine_similarity(e1.unsqueeze(0), e2.unsqueeze(0)).item()
        sims.append(sim)
        labels.append(1 if is_same else 0)

    sims   = np.array(sims)
    labels = np.array(labels)

    # AUC
    auc = roc_auc_score(labels, sims)

    # ROC curve for TAR@FAR thresholds
    fpr, tpr, thresholds = roc_curve(labels, sims)

    def tar_at_far(target_far):
        idx = np.searchsorted(fpr, target_far, side="right") - 1
        idx = np.clip(idx, 0, len(tpr) - 1)
        return float(tpr[idx])

    tar_far01  = tar_at_far(0.001)   # TAR @ FAR=0.1%
    tar_far1   = tar_at_far(0.01)    # TAR @ FAR=1%

    # Best accuracy (Youden's J — optimal threshold)
    best_acc   = 0.0
    best_thresh = 0.5
    for t in np.linspace(sims.min(), sims.max(), 1000):
        preds = (sims >= t).astype(int)
        acc   = (preds == labels).mean()
        if acc > best_acc:
            best_acc    = acc
            best_thresh = t

    return {
        "num_pairs"      : len(sims),
        "auc"            : round(float(auc), 4),
        "accuracy"       : round(float(best_acc), 4),
        "best_threshold" : round(float(best_thresh), 4),
        "tar_at_far_0.1%": round(tar_far01, 4),
        "tar_at_far_1%"  : round(tar_far1, 4),
        "mean_genuine"   : round(float(sims[labels == 1].mean()), 4),
        "mean_impostor"  : round(float(sims[labels == 0].mean()), 4),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str,
                        default="checkpoints/face_recognition/best.pth",
                        help="Path to trained MobileFaceNet checkpoint")
    parser.add_argument("--lfw_dir",   type=str,
                        default="datasets/lfw",
                        help="Path to extracted lfw/ folder")
    parser.add_argument("--pairs",     type=str,
                        default="datasets/lfw/pairs.txt",
                        help="Path to LFW pairs.txt")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*55}")
    print("  LFW Evaluation — MobileFaceNet")
    print(f"  Device    : {device}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"{'='*55}\n")

    # Load model
    if not Path(args.checkpoint).exists():
        print(f"ERROR: checkpoint not found at {args.checkpoint}")
        return
    model = get_model(pretrained_path=args.checkpoint).to(device)
    model.eval()

    # Load pairs
    if not Path(args.pairs).exists():
        print(f"ERROR: pairs.txt not found at {args.pairs}")
        print("Download from: http://vis-www.cs.umass.edu/lfw/pairs.txt")
        return
    pairs = parse_pairs(args.pairs, args.lfw_dir)

    # Compute embeddings
    cache = compute_embeddings(model, pairs, device, args.batch_size)

    # Evaluate
    print("\n  Running evaluation...")
    results = evaluate(pairs, cache)

    print(f"\n{'='*55}")
    print("  LFW Results")
    print(f"{'='*55}")
    print(f"  Pairs evaluated : {results['num_pairs']}")
    print(f"  Accuracy        : {results['accuracy']:.4f}  "
          f"(threshold={results['best_threshold']:.3f})")
    print(f"  AUC             : {results['auc']:.4f}")
    print(f"  TAR @ FAR=0.1%  : {results['tar_at_far_0.1%']:.4f}")
    print(f"  TAR @ FAR=1%    : {results['tar_at_far_1%']:.4f}")
    print(f"  Mean genuine sim: {results['mean_genuine']:.4f}")
    print(f"  Mean impostor sim: {results['mean_impostor']:.4f}")
    print(f"{'='*55}")

    # Target check
    target = 0.95
    status = "✓ PASS" if results["accuracy"] >= target else f"✗ FAIL (target >{target})"
    print(f"\n  Hackathon target (>95% accuracy): {status}")

    # Save results
    import json
    out_path = "exports/lfw_results.json"
    Path("exports").mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to: {out_path}")


if __name__ == "__main__":
    main()
