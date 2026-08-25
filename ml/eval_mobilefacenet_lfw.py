"""
LFW evaluation using MobileFaceNet checkpoint.
Run from ml/ root:
    python eval_mobilefacenet_lfw.py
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
from model import get_model   # MobileFaceNet

CHECKPOINT = "checkpoints/face_recognition/best.pth"
LFW_DIR    = Path("datasets/lfw")
PAIRS_FILE = "datasets/lfw/pairs.txt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Load MobileFaceNet with trained weights
model = get_model(pretrained_path=CHECKPOINT).to(device)
model.eval()
print(f"MobileFaceNet loaded from {CHECKPOINT}")

# Parse pairs.txt
pairs = []
with open(PAIRS_FILE) as f:
    lines = f.read().strip().splitlines()[1:]
for line in lines:
    parts = line.strip().split()
    if len(parts) == 3:
        name = parts[0]
        i1, i2 = int(parts[1]), int(parts[2])
        p1 = str(LFW_DIR / name / f"{name}_{i1:04d}.jpg")
        p2 = str(LFW_DIR / name / f"{name}_{i2:04d}.jpg")
        pairs.append((p1, p2, True))
    elif len(parts) == 4:
        n1, i1, n2, i2 = parts[0], int(parts[1]), parts[2], int(parts[3])
        p1 = str(LFW_DIR / n1 / f"{n1}_{i1:04d}.jpg")
        p2 = str(LFW_DIR / n2 / f"{n2}_{i2:04d}.jpg")
        pairs.append((p1, p2, False))

print(f"Pairs: {len(pairs)} ({sum(1 for _,_,s in pairs if s)} genuine, {sum(1 for _,_,s in pairs if not s)} impostor)")

# Compute embeddings
cache = {}
all_paths = list({p for pair in pairs for p in pair[:2]})
print(f"Computing embeddings for {len(all_paths)} images...")

with torch.no_grad():
    for i in tqdm(range(0, len(all_paths), 64)):
        batch_paths = all_paths[i:i+64]
        tensors, valid = [], []
        for p in batch_paths:
            img = cv2.imread(p)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (112, 112)).astype("float32") / 127.5 - 1.0
            tensors.append(torch.from_numpy(img).permute(2, 0, 1))
            valid.append(p)
        if not tensors:
            continue
        batch = torch.stack(tensors).to(device)
        embs  = model(batch)
        embs  = F.normalize(embs, p=2, dim=1)
        for path, emb in zip(valid, embs):
            cache[path] = emb.cpu()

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
for t in np.linspace(-1, 1, 1000):
    acc = ((sims >= t) == labels).mean()
    if acc > best_acc:
        best_acc, best_t = acc, t

fpr, tpr, _ = roc_curve(labels, sims)
idx   = np.searchsorted(fpr, 0.001, "right") - 1
tar01 = float(tpr[max(idx, 0)])

print()
print("=" * 50)
print("  LFW Results — MobileFaceNet (30 epochs)")
print("=" * 50)
print(f"  Pairs evaluated  : {len(sims)}")
print(f"  Accuracy         : {best_acc:.4f}  @ threshold={best_t:.3f}")
print(f"  AUC              : {auc:.4f}")
print(f"  TAR @ FAR=0.1%%  : {tar01:.4f}")
print(f"  Mean genuine sim : {sims[labels==1].mean():.4f}")
print(f"  Mean impostor sim: {sims[labels==0].mean():.4f}")
print("=" * 50)
status = "PASS" if best_acc >= 0.95 else "FAIL"
print(f"  Hackathon target (>95%%): {status}")
print("=" * 50)
