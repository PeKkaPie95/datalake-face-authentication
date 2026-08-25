"""
Face Recognition Training Script — MobileFaceNet + ArcFace

Tuned for:  RTX 3060 12GB  |  16 GB RAM  |  CUDA 13.3  |  PyTorch 2.3
Batch size : 64 (fp16) with gradient accumulation × 2 → effective 128
Expected time: ~10-14 hours for 30 epochs on CASIA-WebFace

Run:
    python training/face_recognition/train.py

Resume interrupted training:
    python training/face_recognition/train.py --resume checkpoints/face_recognition/best.pth

Fine-tune from a checkpoint (e.g. after adding Indian faces):
    python training/face_recognition/train.py --resume checkpoints/face_recognition/best.pth --epochs 10
"""

import sys
import os
from pathlib import Path

# Path fix: can be run from anywhere, always resolves to ml/ root
_ML_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ML_ROOT))
sys.path.insert(0, str(_ML_ROOT / 'training' / 'face_recognition'))
os.chdir(_ML_ROOT)


import sys
from pathlib import Path

_ML_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ML_ROOT))
sys.path.insert(0, str(_ML_ROOT / "training" / "face_recognition"))
import os; os.chdir(_ML_ROOT)

import argparse
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
# FIXED: Use torch.amp instead of deprecated torch.cuda.amp
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.tensorboard import SummaryWriter

from model   import MobileFaceNet, get_model, count_params
from loss    import ArcFaceLoss
from dataset_face import get_dataloaders


# ── Config ────────────────────────────────────────────────────────────────────

CFG = {
    # Paths — relative to ml/ directory
    "train_dir"      : "datasets/face_recognition/train",
    "val_dir"        : "datasets/face_recognition/val",
    "checkpoint_dir" : "checkpoints/face_recognition",
    "log_dir"        : "logs/face_recognition",

    # Model
    "embedding_size" : 512,

    # Training — tuned for RTX 3060 12GB VRAM
    "epochs"         : 30,
    "batch_size"     : 64,      # safe for 12GB VRAM with fp16
    "grad_accum"     : 2,       # effective batch = 64 × 2 = 128
    "num_workers"    : 4,       # Windows: keep at 4, increase to 8 if CPU allows

    # Optimiser
    "lr"             : 1e-4,
    "weight_decay"   : 5e-4,
    "max_lr"         : 1e-4,

    # ArcFace hyperparameters
    "arc_margin"     : 0.5,
    "arc_scale"      : 64.0,

    # FIXED: Mixed precision — use device string instead of deprecated API
    "use_amp"        : False,
    "amp_device"     : "cuda",   # passed to torch.amp.autocast()

    # Checkpointing
    "save_every"     : 5,
}


# ── Training loop ─────────────────────────────────────────────────────────────

def train_epoch(model, arc_head, loader, optimiser, scaler, scheduler,
                device, epoch, writer, grad_accum):
    model.train()
    arc_head.train()

    total_loss, total = 0.0, 0
    optimiser.zero_grad()
    t0 = time.time()

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # FIXED: torch.amp.autocast with device_type string
        with autocast(device_type=CFG["amp_device"], enabled=CFG["use_amp"]):
            embeddings = model(images)
            loss       = arc_head(embeddings, labels) / grad_accum

        scaler.scale(loss).backward()

        # Gradient accumulation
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
        total      += labels.size(0)

        if step % 100 == 0:
            elapsed = time.time() - t0
            eta_min = (elapsed / max(step, 1)) * (len(loader) - step) / 60
            print(
                f"  Epoch {epoch:02d}  step {step:04d}/{len(loader)}  "
                f"loss {total_loss / (step + 1):.4f}  "
                f"lr {scheduler.get_last_lr()[0]:.2e}  "
                f"elapsed {elapsed:.0f}s  ETA {eta_min:.0f}min"
            )

    avg_loss = total_loss / len(loader)
    writer.add_scalar("train/loss", avg_loss, epoch)
    writer.add_scalar("train/lr",   scheduler.get_last_lr()[0], epoch)
    return avg_loss


@torch.no_grad()
def val_epoch(model, arc_head, loader, device, epoch, writer):
    model.eval()
    arc_head.eval()
    total_loss = 0.0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # FIXED: same autocast fix
        with autocast(device_type=CFG["amp_device"], enabled=CFG["use_amp"]):
            embeddings = model(images)
            loss       = arc_head(embeddings, labels)
        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    writer.add_scalar("val/loss", avg_loss, epoch)
    return avg_loss


def save_checkpoint(model, arc_head, optimiser, epoch, val_loss, path):
    torch.save({
        "epoch"           : epoch,
        "val_loss"        : val_loss,
        "model_state"     : model.state_dict(),
        "arc_head_state"  : arc_head.state_dict(),
        "optimiser_state" : optimiser.state_dict(),
    }, path)
    print(f"  Saved checkpoint → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",     type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--batch_size", type=int, default=CFG["batch_size"])
    parser.add_argument("--epochs",     type=int, default=CFG["epochs"])
    args = parser.parse_args()
    CFG["batch_size"] = args.batch_size
    CFG["epochs"]     = args.epochs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print("  MobileFaceNet + ArcFace Training")
    print(f"  Device : {device}")
    if device.type == "cuda":
        print(f"  GPU    : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  VRAM   : {vram:.1f} GB")
        print(f"  CUDA   : {torch.version.cuda}")
    print(f"  AMP    : {'enabled (fp16)' if CFG['use_amp'] else 'disabled'}")
    print(f"  Batch  : {CFG['batch_size']} × {CFG['grad_accum']} accum = {CFG['batch_size']*CFG['grad_accum']} effective")
    print(f"  Epochs : {CFG['epochs']}")
    print(f"{'='*60}\n")

    Path(CFG["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    Path(CFG["log_dir"]).mkdir(parents=True, exist_ok=True)

    print("Loading datasets...")
    train_loader, val_loader, num_classes = get_dataloaders(
        CFG["train_dir"], CFG["val_dir"],
        batch_size=CFG["batch_size"],
        num_workers=CFG["num_workers"],
    )
    print(f"  Classes (identities): {num_classes}")

    model    = MobileFaceNet(CFG["embedding_size"]).to(device)
    arc_head = ArcFaceLoss(
        num_classes=num_classes,
        embedding_size=CFG["embedding_size"],
        margin=CFG["arc_margin"],
        scale=CFG["arc_scale"],
    ).to(device)

    print(f"\nModel: {count_params(model)}")

    # Weight decay skips BatchNorm and bias params
    no_decay = ["bias", "bn"]
    param_groups = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)],
         "weight_decay": CFG["weight_decay"]},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
        {"params": arc_head.parameters(), "weight_decay": CFG["weight_decay"]},
    ]
    optimiser = AdamW(param_groups, lr=CFG["lr"])

    total_steps = CFG["epochs"] * len(train_loader) // CFG["grad_accum"]
    scheduler   = OneCycleLR(
        optimiser, max_lr=CFG["max_lr"],
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy="cos",
    )

    # FIXED: torch.amp.GradScaler with device string
    scaler = GradScaler(device=CFG["amp_device"], enabled=CFG["use_amp"])
    writer = SummaryWriter(CFG["log_dir"])

    start_epoch = 1
    best_loss   = float("inf")

    if args.resume and Path(args.resume).exists():
        print(f"\nResuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        arc_head.load_state_dict(ckpt["arc_head_state"])
        optimiser.load_state_dict(ckpt["optimiser_state"])
        start_epoch = ckpt["epoch"] + 1
        best_loss   = ckpt["val_loss"]
        print(f"  Resuming from epoch {start_epoch}  (best val_loss={best_loss:.4f})")

    # Estimate time remaining
    steps_per_epoch = len(train_loader)
    print(f"\n  Steps per epoch: {steps_per_epoch}")
    print(f"  Training for {CFG['epochs']} epochs (~10-14 hours on RTX 3060)\n")
    print(f"  TIP: Monitor with: tensorboard --logdir {CFG['log_dir']}\n")

    for epoch in range(start_epoch, CFG["epochs"] + 1):
        t_epoch = time.time()

        train_loss = train_epoch(
            model, arc_head, train_loader, optimiser,
            scaler, scheduler, device, epoch, writer, CFG["grad_accum"]
        )
        val_loss = val_epoch(model, arc_head, val_loader, device, epoch, writer)

        epoch_time = time.time() - t_epoch
        epochs_left = CFG["epochs"] - epoch
        eta_hours = (epoch_time * epochs_left) / 3600

        print(
            f"\nEpoch {epoch:02d}/{CFG['epochs']}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"[{epoch_time/60:.1f} min/epoch  ETA ~{eta_hours:.1f}h]\n"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(
                model, arc_head, optimiser, epoch, val_loss,
                f"{CFG['checkpoint_dir']}/best.pth"
            )
            print(f"  ★ New best val_loss: {best_loss:.4f}")

        if epoch % CFG["save_every"] == 0:
            save_checkpoint(
                model, arc_head, optimiser, epoch, val_loss,
                f"{CFG['checkpoint_dir']}/epoch_{epoch:02d}.pth"
            )

    writer.close()
    print(f"\n{'='*60}")
    print(f"  Training complete!")
    print(f"  Best val_loss : {best_loss:.4f}")
    print(f"  Checkpoint    : {CFG['checkpoint_dir']}/best.pth")
    print(f"\n  Next step → python training\\liveness_model\\train.py")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
