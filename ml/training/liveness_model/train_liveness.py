"""
Liveness Detection Training Script

Tuned for: RTX 3060 12GB | 16 GB RAM | CUDA 13.3 | PyTorch 2.3
Batch size: 128 (fp16)
Expected time: ~4-6 hours for 25 epochs on LCC-FASD + NUAA

Run:
    python training/liveness_model/train.py

Resume:
    python training/liveness_model/train.py --resume checkpoints/liveness/best.pth
"""

import sys
import os
from pathlib import Path

# Path fix: can be run from anywhere, always resolves to ml/ root
_ML_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ML_ROOT))
sys.path.insert(0, str(_ML_ROOT / 'training' / 'liveness_model'))
os.chdir(_ML_ROOT)


import sys
from pathlib import Path

_ML_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ML_ROOT))
sys.path.insert(0, str(_ML_ROOT / "training" / "liveness_model"))
import os; os.chdir(_ML_ROOT)

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
# FIXED: Use torch.amp instead of deprecated torch.cuda.amp
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import roc_auc_score

from model_liveness import LivenessModel, count_params
from dataset_liveness import get_dataloaders


# ── Config ────────────────────────────────────────────────────────────────────

CFG = {
    "train_dir"      : "datasets/liveness/train",
    "val_dir"        : "datasets/liveness/val",
    "checkpoint_dir" : "checkpoints/liveness",
    "log_dir"        : "logs/liveness",

    "epochs"         : 25,
    "batch_size"     : 128,     # safe for RTX 3060 12GB with fp16
    "num_workers"    : 4,

    "lr"             : 3e-4,
    "weight_decay"   : 1e-4,
    "min_lr"         : 1e-6,

    "focal_gamma"    : 2.0,     # Focal loss — focuses on hard spoof examples

    # FIXED: Use device string for torch.amp
    "use_amp"        : True,
    "amp_device"     : "cuda",

    "save_every"     : 5,
}


# ── Focal Loss ─────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss — better than cross-entropy for imbalanced real/spoof datasets.
    gamma=2 focuses training on hard-to-classify spoof examples.
    """

    def __init__(self, gamma: float = 2.0, weight=None):
        super().__init__()
        self.gamma  = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        p_t     = torch.exp(-ce_loss)
        focal   = ((1 - p_t) ** self.gamma) * ce_loss
        return focal.mean()


# ── Metrics ────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss               = 0.0
    all_probs, all_labels    = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # FIXED: torch.amp.autocast with device_type
        with autocast(device_type=CFG["amp_device"], enabled=CFG["use_amp"]):
            logits = model(images)
            loss   = criterion(logits, labels)

        total_loss += loss.item()
        probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
        all_probs.extend(probs)
        all_labels.extend(labels.cpu().numpy())

    avg_loss   = total_loss / len(loader)
    preds      = (np.array(all_probs) >= 0.5).astype(int)
    labels_arr = np.array(all_labels)

    auc  = roc_auc_score(labels_arr, all_probs) if len(set(all_labels)) > 1 else 0.0
    acc  = (labels_arr == preds).mean()

    spoof_mask = labels_arr == 0
    real_mask  = labels_arr == 1
    apcer = (preds[spoof_mask] == 1).mean() if spoof_mask.any() else 0.0
    bpcer = (preds[real_mask]  == 0).mean() if real_mask.any()  else 0.0
    acer  = (apcer + bpcer) / 2

    return {
        "loss" : avg_loss,
        "acc"  : float(acc),
        "auc"  : float(auc),
        "apcer": float(apcer),
        "bpcer": float(bpcer),
        "acer" : float(acer),
    }


# ── Training loop ─────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimiser, criterion, scaler, scheduler,
                device, epoch, writer):
    model.train()
    total_loss, total, correct = 0.0, 0, 0
    t0 = time.time()

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # FIXED: torch.amp.autocast with device_type
        with autocast(device_type=CFG["amp_device"], enabled=CFG["use_amp"]):
            logits = model(images)
            loss   = criterion(logits, labels)

        optimiser.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimiser)
        scaler.update()

        total_loss += loss.item()
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += labels.size(0)

        if step % 50 == 0:
            elapsed = time.time() - t0
            eta_min = (elapsed / max(step, 1)) * (len(loader) - step) / 60
            print(
                f"  Epoch {epoch:02d}  step {step:04d}/{len(loader)}  "
                f"loss {total_loss/(step+1):.4f}  "
                f"acc {correct/total:.3f}  "
                f"elapsed {elapsed:.0f}s  ETA {eta_min:.0f}min"
            )

    scheduler.step()
    avg_loss = total_loss / len(loader)
    writer.add_scalar("train/loss", avg_loss, epoch)
    writer.add_scalar("train/acc",  correct / total, epoch)
    return avg_loss, correct / total


def save_checkpoint(model, optimiser, epoch, metrics, path):
    torch.save({
        "epoch"           : epoch,
        "metrics"         : metrics,
        "model_state"     : model.state_dict(),
        "optimiser_state" : optimiser.state_dict(),
    }, path)
    print(f"  Saved → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",     type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=CFG["batch_size"])
    parser.add_argument("--epochs",     type=int, default=CFG["epochs"])
    args = parser.parse_args()
    CFG["batch_size"] = args.batch_size
    CFG["epochs"]     = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print("  Liveness Detection Training")
    print(f"  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM   : {vram:.1f} GB")
    print(f"  AMP    : {'enabled (fp16)' if CFG['use_amp'] else 'disabled'}")
    print(f"  Batch  : {CFG['batch_size']}")
    print(f"  Epochs : {CFG['epochs']}")
    print(f"{'='*60}\n")

    Path(CFG["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    Path(CFG["log_dir"]).mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    train_loader, val_loader = get_dataloaders(
        CFG["train_dir"], CFG["val_dir"],
        batch_size=CFG["batch_size"],
        num_workers=CFG["num_workers"],
    )

    model     = LivenessModel().to(device)
    criterion = FocalLoss(gamma=CFG["focal_gamma"])
    optimiser = AdamW(model.parameters(), lr=CFG["lr"],
                      weight_decay=CFG["weight_decay"])
    scheduler = CosineAnnealingLR(optimiser, T_max=CFG["epochs"],
                                  eta_min=CFG["min_lr"])

    # FIXED: torch.amp.GradScaler with device string
    scaler = GradScaler(device=CFG["amp_device"], enabled=CFG["use_amp"])
    writer = SummaryWriter(CFG["log_dir"])

    print(f"\nModel: {count_params(model)}\n")
    print(f"  TIP: Monitor with: tensorboard --logdir {CFG['log_dir']}\n")

    start_epoch = 1
    best_acer   = 1.0

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        optimiser.load_state_dict(ckpt["optimiser_state"])
        start_epoch = ckpt["epoch"] + 1
        best_acer   = ckpt["metrics"].get("acer", 1.0)
        print(f"Resuming from epoch {start_epoch}  (best ACER={best_acer:.4f})")

    for epoch in range(start_epoch, CFG["epochs"] + 1):
        t0 = time.time()

        train_loss, train_acc = train_epoch(
            model, train_loader, optimiser, criterion,
            scaler, scheduler, device, epoch, writer
        )
        metrics    = evaluate(model, val_loader, device, criterion)
        epoch_time = time.time() - t0
        epochs_left = CFG["epochs"] - epoch
        eta_hours   = (epoch_time * epochs_left) / 3600

        print(
            f"\nEpoch {epoch:02d}/{CFG['epochs']}  "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.3f}\n"
            f"  Val   loss={metrics['loss']:.4f}  acc={metrics['acc']:.3f}  "
            f"AUC={metrics['auc']:.4f}\n"
            f"  APCER={metrics['apcer']:.4f}  BPCER={metrics['bpcer']:.4f}  "
            f"ACER={metrics['acer']:.4f}  "
            f"[{epoch_time/60:.1f} min/epoch  ETA ~{eta_hours:.1f}h]\n"
        )

        for k, v in metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)

        if metrics["acer"] < best_acer:
            best_acer = metrics["acer"]
            save_checkpoint(model, optimiser, epoch, metrics,
                            f"{CFG['checkpoint_dir']}/best.pth")
            print(f"  ★ New best ACER: {best_acer:.4f}")

        if epoch % CFG["save_every"] == 0:
            save_checkpoint(model, optimiser, epoch, metrics,
                            f"{CFG['checkpoint_dir']}/epoch_{epoch:02d}.pth")

    writer.close()
    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best ACER : {best_acer:.4f}  (target < 0.05)")
    print(f"  Checkpoint: {CFG['checkpoint_dir']}/best.pth")
    print(f"\n  Next step → python optimization\\export_tflite.py --model all")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
