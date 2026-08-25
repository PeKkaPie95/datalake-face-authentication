"""
Stage 1: Train the IR-100 Teacher Model with ArcFace loss.

Run this FIRST. The resulting checkpoint is used by distill.py
to supervise MobileFaceNet (student) training.

Tuned for RTX 3060 12GB VRAM:
  - fp16 mixed precision (essential — IR-100 is large)
  - Batch 32 + grad accumulation 8 → effective batch 256
  - ~8–10 hours on RTX 3060 for 30 epochs over CASIA-WebFace

Run:
    cd ml
    python training/face_recognition/train_teacher.py

Resume interrupted training:
    python training/face_recognition/train_teacher.py --resume checkpoints/teacher/best.pth

FIXED vs original:
  - torch.cuda.amp.GradScaler  → torch.amp.GradScaler(device="cuda")
  - torch.cuda.amp.autocast    → torch.amp.autocast(device_type="cuda")
  - torch.load weights_only=True (suppresses PyTorch 2.x security warning)
"""

import sys
import os
import argparse
from pathlib import Path

# Path fix — works no matter which directory you run from
_ML_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ML_ROOT))
sys.path.insert(0, str(_ML_ROOT / 'training' / 'face_recognition'))
os.chdir(_ML_ROOT)
import time
from pathlib import Path

import torch
import torch.nn as nn
# FIXED: Use torch.amp instead of deprecated torch.cuda.amp
from torch.amp import GradScaler, autocast
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.tensorboard import SummaryWriter

from teacher_model import get_teacher
from loss import ArcFaceLoss
from dataset_face import get_dataloaders


# ── Config ────────────────────────────────────────────────────────────────────

CFG = {
    "train_dir"      : "datasets/face_recognition/train",
    "val_dir"        : "datasets/face_recognition/val",
    "checkpoint_dir" : "checkpoints/teacher",
    "log_dir"        : "logs/teacher",

    "teacher_size"   : "ir100",   # "ir50" trains faster, still very good
    "embedding_size" : 512,

    # RTX 3060 12GB tuning — IR-100 is large, keep batch small, accumulate
    "epochs"         : 30,
    "batch_size"     : 32,        # 32 is safe for IR-100 on 12GB VRAM with fp16
    "grad_accum"     : 8,         # effective batch = 32 × 8 = 256
    "num_workers"    : 4,

    # SGD + momentum — standard and proven for ArcFace training
    "lr"             : 0.1,
    "momentum"       : 0.9,
    "weight_decay"   : 5e-4,

    # ArcFace standard settings
    "arc_margin"     : 0.5,
    "arc_scale"      : 64.0,

    # FIXED: device string for torch.amp
    "use_amp"        : True,
    "amp_device"     : "cuda",

    "save_every"     : 5,
    "T_0"            : 10,        # cosine restart period (epochs)
    "T_mult"         : 2,
    "eta_min"        : 1e-5,
}


# ── Training loop ─────────────────────────────────────────────────────────────

def train_epoch(model, arc_head, loader, optimiser, scaler, scheduler,
                device, epoch, writer, grad_accum):
    model.train()
    arc_head.train()
    total_loss = 0.0
    optimiser.zero_grad()
    t0 = time.time()

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # FIXED: torch.amp.autocast with device_type string
        with autocast(device_type=CFG["amp_device"], enabled=CFG["use_amp"]):
            emb  = model(images)
            loss = arc_head(emb, labels) / grad_accum

        scaler.scale(loss).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(arc_head.parameters()),
                max_norm=5.0
            )
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            optimiser.zero_grad()

        total_loss += loss.item() * grad_accum

        if step % 200 == 0:
            elapsed = time.time() - t0
            eta_min = (elapsed / max(step, 1)) * (len(loader) - step) / 60
            print(
                f"  Teacher epoch {epoch:02d}  step {step:04d}/{len(loader)}"
                f"  loss {total_loss/(step+1):.4f}"
                f"  lr {scheduler.get_last_lr()[0]:.2e}"
                f"  ETA {eta_min:.0f}min"
            )

    avg = total_loss / len(loader)
    writer.add_scalar("teacher/train_loss", avg, epoch)
    writer.add_scalar("teacher/lr",         scheduler.get_last_lr()[0], epoch)
    return avg


@torch.no_grad()
def val_epoch(model, arc_head, loader, device, epoch, writer):
    model.eval()
    arc_head.eval()
    total = 0.0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        # FIXED: autocast with device_type
        with autocast(device_type=CFG["amp_device"], enabled=CFG["use_amp"]):
            total += arc_head(model(images), labels).item()
    avg = total / len(loader)
    writer.add_scalar("teacher/val_loss", avg, epoch)
    return avg


def save_checkpoint(model, arc_head, optimiser, epoch, val_loss, path):
    torch.save({
        "epoch"           : epoch,
        "val_loss"        : val_loss,
        "model_state"     : model.state_dict(),
        "arc_head_state"  : arc_head.state_dict(),
        "optimiser_state" : optimiser.state_dict(),
    }, path)
    print(f"  Saved teacher → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",     type=str, default=None)
    parser.add_argument("--teacher",    type=str, default=CFG["teacher_size"],
                        choices=["ir50", "ir100"])
    parser.add_argument("--batch_size", type=int, default=CFG["batch_size"])
    parser.add_argument("--epochs",     type=int, default=CFG["epochs"])
    args = parser.parse_args()

    CFG["teacher_size"] = args.teacher
    CFG["batch_size"]   = args.batch_size
    CFG["epochs"]       = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print(f"  Stage 1: Teacher Training ({CFG['teacher_size'].upper()} + ArcFace)")
    if device.type == "cuda":
        print(f"  GPU  : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"  Batch  : {CFG['batch_size']} × {CFG['grad_accum']} accum = {CFG['batch_size']*CFG['grad_accum']} effective")
    print(f"  Epochs : {CFG['epochs']}")
    print(f"  AMP    : {'enabled (fp16)' if CFG['use_amp'] else 'disabled'}")
    print(f"{'='*60}\n")

    Path(CFG["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    Path(CFG["log_dir"]).mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    train_loader, val_loader, num_classes = get_dataloaders(
        CFG["train_dir"], CFG["val_dir"],
        batch_size=CFG["batch_size"],
        num_workers=CFG["num_workers"],
    )
    print(f"  Identities: {num_classes}")

    print(f"\nBuilding {CFG['teacher_size'].upper()} teacher...")
    model    = get_teacher(CFG["teacher_size"], embedding_size=CFG["embedding_size"]).to(device)
    arc_head = ArcFaceLoss(
        num_classes=num_classes,
        embedding_size=CFG["embedding_size"],
        margin=CFG["arc_margin"],
        scale=CFG["arc_scale"],
    ).to(device)

    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Teacher params : {params_m:.1f}M")
    print(f"  VRAM estimate  : ~{params_m * 4 * 3 / 1000:.1f} GB (fp32 × 3 for grads+optimizer)")
    print(f"  With fp16 AMP  : ~{params_m * 2 * 3 / 1000:.1f} GB  ← fits in 12GB ✓")

    # SGD + momentum — standard for large-scale ArcFace training
    # Better generalisation than Adam for this task
    optimiser = SGD(
        list(model.parameters()) + list(arc_head.parameters()),
        lr=CFG["lr"],
        momentum=CFG["momentum"],
        weight_decay=CFG["weight_decay"],
    )
    scheduler = CosineAnnealingWarmRestarts(
        optimiser,
        T_0=CFG["T_0"] * len(train_loader) // CFG["grad_accum"],
        T_mult=CFG["T_mult"],
        eta_min=CFG["eta_min"],
    )

    # FIXED: torch.amp.GradScaler with device string
    scaler = GradScaler(device=CFG["amp_device"], enabled=CFG["use_amp"])
    writer = SummaryWriter(CFG["log_dir"])

    start_epoch = 1
    best_loss   = float("inf")

    if args.resume and Path(args.resume).exists():
        # FIXED: weights_only=True suppresses PyTorch 2.x security warning
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        arc_head.load_state_dict(ckpt["arc_head_state"])
        optimiser.load_state_dict(ckpt["optimiser_state"])
        start_epoch = ckpt["epoch"] + 1
        best_loss   = ckpt["val_loss"]
        print(f"\nResumed from epoch {start_epoch}  best_loss={best_loss:.4f}")

    print(f"\n  TIP: Monitor with: tensorboard --logdir {CFG['log_dir']}")
    print(f"  Estimated time : ~8–10 hours on RTX 3060\n")

    for epoch in range(start_epoch, CFG["epochs"] + 1):
        t0 = time.time()

        train_loss = train_epoch(
            model, arc_head, train_loader, optimiser,
            scaler, scheduler, device, epoch, writer, CFG["grad_accum"]
        )
        val_loss   = val_epoch(model, arc_head, val_loader, device, epoch, writer)

        elapsed     = (time.time() - t0) / 60
        remaining   = elapsed * (CFG["epochs"] - epoch)
        print(
            f"\nEpoch {epoch:02d}/{CFG['epochs']}"
            f"  train={train_loss:.4f}  val={val_loss:.4f}"
            f"  [{elapsed:.1f}min/epoch  ~{remaining:.0f}min remaining]\n"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(model, arc_head, optimiser, epoch, val_loss,
                            f"{CFG['checkpoint_dir']}/best.pth")
            print(f"  ★ New best: {best_loss:.4f}")

        if epoch % CFG["save_every"] == 0:
            save_checkpoint(model, arc_head, optimiser, epoch, val_loss,
                            f"{CFG['checkpoint_dir']}/epoch_{epoch:02d}.pth")

    writer.close()
    print(f"\n{'='*60}")
    print(f"  Teacher training complete!")
    print(f"  Best val_loss : {best_loss:.4f}")
    print(f"  Checkpoint    : {CFG['checkpoint_dir']}/best.pth")
    print(f"\n  Next step → python training/face_recognition/distill.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
