"""
LFW evaluation with MTCNN face alignment for MobileFaceNet.
Run from ml/ root:
    python eval_mobilefacenet_lfw_aligned.py
"""
import sys, os
sys.path.insert(0, '.')
sys.path.insert(0, 'training/face_recognition')

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, roc_curve
from model import get_model

try:
    from facenet_pytorch import MTCNN
    HAS_MTCNN = True
    print("MTCNN available — using face alignment")
except ImportError:
    HAS_MTCNN = False
    print("MTCNN not available — falling back to center crop")

CHECKPOINT = "checkpoints/face_recognition/best.pth"
LFW_DIR    = Path("datasets/lfw")
PAIRS_FILE = "datasets/lfw/pairs.txt"
IMG_SIZE   = 112

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Load MTCNN aligner
if HAS_MTCNN:
    mtcnn = MTCNN(
        image_size=IMG_SIZE,
        margin=14,
        min_face_size=40,
        thresholds=[0.6, 0.7, 0.7],
        factor=0.709,
        post_process=False,   # returns 0-255 uint8
        device=device,
        keep_all=False,
    )

# Load MobileFaceNet
model = get_model(pretrained_path=CHECKPOINT).to(device)
model.eval()
print(f"MobileFaceNet loaded from {CHECKPOINT}")

# Parse pairs
pairs = []
with open(PAIRS_FILE) as f:
    lines = f.read().strip().splitlines()[1:]
for line in lines:
    parts = line.strip().split()
    if len(parts) == 3:
        name = parts[0]
        i1, i2 = int(parts[1]), int(parts[2])
        pairs.append((
            str(LFW_DIR / name / f"{name}_{i1:04d}.jpg"),
            str(LFW_DIR / name / f"{name}_{i2:04d}.jpg"),
            True
        ))
    elif len(parts) == 4:
        n1, i1, n2, i2 = parts[0], int(parts[1]), parts[2], int(parts[3])
        pairs.append((
            str(LFW_DIR / n1 / f"{n1}_{i1:04d}.jpg"),
            str(LFW_DIR / n2 / f"{n2}_{i2:04d}.jpg"),
            False
        ))

print(f"Pairs: {len(pairs)} ({sum(1 for _,_,s in pairs if s)} genuine, {sum(1 for _,_,s in pairs if not s)} impostor)")

def load_and_align(img_path):
    """Load image, align with MTCNN, return normalized tensor."""
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if HAS_MTCNN:
        # MTCNN expects PIL or numpy RGB uint8
        from PIL import Image
        pil_img = Image.fromarray(img_rgb)
        face = mtcnn(pil_img)   # returns tensor (3, 112, 112) in 0-255 or None
        if face is None:
            # fallback: center crop
            h, w = img_rgb.shape[:2]
            m = min(h, w)
            top  = (h - m) // 2
            left = (w - m) // 2
            img_rgb = img_rgb[top:top+m, left:left+m]
            img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
            face_np = img_rgb.astype("float32") / 127.5 - 1.0
            return torch.from_numpy(face_np).permute(2, 0, 1)
        # face is (3, H, W) float tensor 0-255
        face_np = face.numpy().transpose(1, 2, 0).astype("float32") / 127.5 - 1.0
        return torch.from_numpy(face_np).permute(2, 0, 1)
    else:
        img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)).astype("float32") / 127.5 - 1.0
        return torch.from_numpy(img_rgb).permute(2, 0, 1)

# Compute embeddings
all_paths = list({p for pair in pairs for p in pair[:2]})
print(f"Aligning and embedding {len(all_paths)} images...")

cache = {}
failed = 0
BATCH = 32

with torch.no_grad():
    for i in tqdm(range(0, len(all_paths), BATCH)):
        batch_paths = all_paths[i:i+BATCH]
        tensors, valid = [], []
        for p in batch_paths:
            t = load_and_align(p)
            if t is None:
                failed += 1
                continue
            tensors.append(t)
            valid.append(p)
        if not tensors:
            continue
        batch = torch.stack(tensors).to(device)
        embs  = model(batch)
        embs  = F.normalize(embs, p=2, dim=1)
        for path, emb in zip(valid, embs):
            cache[path] = emb.cpu()

print(f"  Embedded {len(cache)} images  ({failed} failed alignment)")

# Evaluate
sims, labels = [], []
for p1, p2, same in pairs:
    if p1 not in cache or p2 not in cache:
        continue
    s = F.cosine_similarity(cache[p1].unsqueeze(0), cache[p2].unsqueeze(0)).item()
    sims.append(s)
    labels.append(1 if same else 0)

sims   = np.array(sims)
labels = np.array(labels)
auc    = roc_auc_score(labels, sims)

best_acc, best_t = 0.0, 0.5
for t in np.linspace(-1, 1, 2000):
    acc = ((sims >= t) == labels).mean()
    if acc > best_acc:
        best_acc, best_t = acc, t

fpr, tpr, _ = roc_curve(labels, sims)
idx   = np.searchsorted(fpr, 0.001, "right") - 1
tar01 = float(tpr[max(idx, 0)])

print()
print("=" * 55)
print("  LFW Results — MobileFaceNet + MTCNN Alignment")
print("=" * 55)
print(f"  Pairs evaluated  : {len(sims)}")
print(f"  Accuracy         : {best_acc:.4f}  @ threshold={best_t:.3f}")
print(f"  AUC              : {auc:.4f}")
print(f"  TAR @ FAR=0.1%%  : {tar01:.4f}")
print(f"  Mean genuine sim : {sims[labels==1].mean():.4f}")
print(f"  Mean impostor sim: {sims[labels==0].mean():.4f}")
print("=" * 55)
status = "PASS" if best_acc >= 0.95 else "FAIL"
print(f"  Hackathon target (>95%%): {status}")
print("=" * 55)
