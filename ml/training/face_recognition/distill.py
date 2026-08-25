import sys
import os
from pathlib import Path

_ML_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ML_ROOT))
sys.path.insert(0, str(_ML_ROOT / "training" / "face_recognition"))
os.chdir(_ML_ROOT)

import argparse
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.tensorboard import SummaryWriter

from model import MobileFaceNet, count_params
from teacher_model import get_teacher
from loss import ArcFaceLoss
from dataset_face import get_dataloaders

CFG = {
    "train_dir"      : "datasets/face_recognition/train",
    "val_dir"        : "datasets/face_recognition/val",
    "teacher_ckpt"   : "checkpoints/teacher/best.pth",
    "checkpoint_dir" : "checkpoints/face_recognition",
    "log_dir"        : "logs/distillation",
    "teacher_size"   : "ir100",
    "embedding_size" : 512,
    "epochs"         : 50,
    "batch_size"     : 32,
    "grad_accum"     : 8,
    "num_workers"    : 0,
    "lr"             : 1e-4,
    "weight_decay"   : 5e-4,
    "lambda_arc"     : 1.0,
    "lambda_feat"    : 5.0,
    "lambda_rkd"     : 5.0,
    "arc_margin"     : 0.5,
    "arc_scale"      : 64.0,
    "use_amp"        : True,
    "amp_device"     : "cuda",
    "save_every"     : 5,
}

class RKDLoss(nn.Module):
    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        s = F.normalize(student, p=2, dim=1).float()
        t = F.normalize(teacher, p=2, dim=1).float()
        s_sim = s @ s.T
        t_sim = t @ t.T
        return F.mse_loss(s_sim, t_sim.detach())

def train_epoch(student, teacher, arc_head, loader, optimiser, scaler, scheduler, rkd_fn, device, epoch, writer, accum):
    student.train()
    arc_head.train()
    teacher.eval()

    total_loss = total_arc = total_feat = total_rkd = 0.0
    optimiser.zero_grad()
    t0 = time.time()

    for step, (images, labels) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type=CFG["amp_device"], enabled=CFG["use_amp"]):
            with torch.no_grad():
                t_emb = teacher(images)

            s_emb  = student(images)

            l_arc  = arc_head(s_emb, labels)
            l_feat = F.mse_loss(s_emb, t_emb)
            l_rkd  = rkd_fn(s_emb, t_emb)

            loss   = (
                CFG["lambda_arc"]  * l_arc  +
                CFG["lambda_feat"] * l_feat +
                CFG["lambda_rkd"]  * l_rkd
            ) / accum

        if not torch.isfinite(loss).all():
            print(f" Skipping batch due to NaN/Inf loss at step {step}")
            optimiser.zero_grad()
            continue

        scaler.scale(loss).backward()

        if (step + 1) % accum == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(list(student.parameters()) + list(arc_head.parameters()), 1.0)
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            optimiser.zero_grad()

        total_loss += loss.item() * accum
        total_arc  += l_arc.item()
        total_feat += l_feat.item()
        total_rkd  += l_rkd.item()

        if step % 100 == 0:
            elapsed = time.time() - t0
            eta_min = (elapsed / max(step, 1)) * (len(loader) - step) / 60
            print(
                f"  Distill epoch {epoch:02d}  step {step:04d}/{len(loader)}"
                f"  loss={total_loss/(step+1):.4f}"
                f"  arc={total_arc/(step+1):.4f}"
                f"  feat={total_feat/(step+1):.4f}"
                f"  rkd={total_rkd/(step+1):.4f}"
                f"  ETA={eta_min:.0f}min"
            )

    n = len(loader)
    writer.add_scalar("distill/train_loss", total_loss / n, epoch)
    writer.add_scalar("distill/arc",        total_arc  / n, epoch)
    writer.add_scalar("distill/feat",       total_feat / n, epoch)
    writer.add_scalar("distill/rkd",        total_rkd  / n, epoch)
    return total_loss / n

@torch.no_grad()
def val_epoch(student, arc_head, loader, device, epoch, writer):
    student.eval()
    arc_head.eval()
    total = 0.0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast(device_type=CFG["amp_device"], enabled=CFG["use_amp"]):
            total += arc_head(student(images), labels).item()
    avg = total / len(loader)
    writer.add_scalar("distill/val_loss", avg, epoch)
    return avg

def save_checkpoint(student, arc_head, optimiser, epoch, val_loss, path):
    torch.save({
        "epoch"           : epoch,
        "val_loss"        : val_loss,
        "model_state"     : student.state_dict(),
        "arc_head_state"  : arc_head.state_dict(),
        "optimiser_state" : optimiser.state_dict(),
    }, path)
    print(f"  Saved -> {path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",       type=str, default=None)
    parser.add_argument("--teacher_ckpt", type=str, default=CFG["teacher_ckpt"])
    parser.add_argument("--batch_size",   type=int, default=CFG["batch_size"])
    parser.add_argument("--epochs",       type=int, default=CFG["epochs"])
    args = parser.parse_args()

    CFG["batch_size"]   = args.batch_size
    CFG["epochs"]       = args.epochs
    CFG["teacher_ckpt"] = args.teacher_ckpt

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*60}")
    print("  Stage 2: Knowledge Distillation")
    print("  IR-100 Teacher  ->  MobileFaceNet Student")
    if device.type == "cuda":
        print(f"  GPU  : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    print(f"  Batch  : {CFG['batch_size']} x {CFG['grad_accum']} accum = {CFG['batch_size']*CFG['grad_accum']} effective")
    print(f"  Epochs : {CFG['epochs']}")
    print(f"  Losses : arcx{CFG['lambda_arc']}  featx{CFG['lambda_feat']}  rkdx{CFG['lambda_rkd']}")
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

    print(f"\nLoading teacher ({CFG['teacher_size'].upper()})...")
    if not Path(CFG["teacher_ckpt"]).exists():
        print(f"  ERROR: {CFG['teacher_ckpt']} not found.")
        print("  Run train_teacher.py first!")
        return

    teacher = get_teacher(
        CFG["teacher_size"],
        pretrained_path=CFG["teacher_ckpt"],
        embedding_size=CFG["embedding_size"],
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    teacher_params = sum(p.numel() for p in teacher.parameters()) / 1e6
    print(f"  Teacher: {teacher_params:.1f}M params - frozen (no gradients)")

    student  = MobileFaceNet(CFG["embedding_size"]).to(device)
    arc_head = ArcFaceLoss(
        num_classes=num_classes,
        embedding_size=CFG["embedding_size"],
        margin=CFG["arc_margin"],
        scale=CFG["arc_scale"],
    ).to(device)
    rkd_fn = RKDLoss()

    print(f"  Student : {count_params(student)}")

    no_decay = ["bias", "bn"]
    grouped  = [
        {"params": [p for n, p in student.named_parameters()
                    if not any(nd in n for nd in no_decay)],
         "weight_decay": CFG["weight_decay"]},
        {"params": [p for n, p in student.named_parameters()
                    if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
        {"params": arc_head.parameters(),
         "weight_decay": CFG["weight_decay"]},
    ]
    optimiser = AdamW(grouped, lr=CFG["lr"])
    scheduler = CosineAnnealingWarmRestarts(
        optimiser,
        T_0=10 * len(train_loader) // CFG["grad_accum"],
        T_mult=2,
        eta_min=1e-6,
    )

    scaler = GradScaler(device=CFG["amp_device"], enabled=CFG["use_amp"])
    writer = SummaryWriter(CFG["log_dir"])

    start_epoch = 1
    best_loss   = float("inf")

    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        student.load_state_dict(ckpt["model_state"])
        arc_head.load_state_dict(ckpt["arc_head_state"])
        optimiser.load_state_dict(ckpt["optimiser_state"])
        start_epoch = ckpt["epoch"] + 1
        best_loss   = ckpt["val_loss"]
        print(f"\nResumed from epoch {start_epoch}  best_val_loss={best_loss:.4f}")

    print(f"\n  TIP: Monitor with: tensorboard --logdir {CFG['log_dir']}")
    print(f"  Estimated time : ~6-8 hours on RTX 3060\n")

    for epoch in range(start_epoch, CFG["epochs"] + 1):
        t0 = time.time()

        train_loss = train_epoch(
            student, teacher, arc_head, train_loader,
            optimiser, scaler, scheduler, rkd_fn,
            device, epoch, writer, CFG["grad_accum"],
        )
        val_loss = val_epoch(student, arc_head, val_loader, device, epoch, writer)
        
        torch.cuda.empty_cache()

        elapsed   = (time.time() - t0) / 60
        remaining = elapsed * (CFG["epochs"] - epoch)
        print(
            f"\nEpoch {epoch:02d}/{CFG['epochs']}"
            f"  train={train_loss:.4f}  val={val_loss:.4f}"
            f"  [{elapsed:.1f}min/epoch  ~{remaining:.0f}min remaining]\n"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            save_checkpoint(student, arc_head, optimiser, epoch, val_loss,
                            f"{CFG['checkpoint_dir']}/best.pth")
            print(f"  * New best val_loss: {best_loss:.4f}")

        if epoch % CFG["save_every"] == 0:
            save_checkpoint(student, arc_head, optimiser, epoch, val_loss,
                            f"{CFG['checkpoint_dir']}/epoch_{epoch:02d}.pth")

    writer.close()
    print(f"\n{'='*60}")
    print(f"  Distillation complete!")
    print(f"  Best val_loss : {best_loss:.4f}")
    print(f"  Checkpoint    : {CFG['checkpoint_dir']}/best.pth")
    print(f"\n  Next step -> python training/liveness_model/train.py")
    print(f"  Then        -> python optimization/export_tflite.py --model all")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()