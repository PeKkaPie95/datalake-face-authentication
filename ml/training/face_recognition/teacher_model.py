"""
IResNet Teacher Model — Pre-activation ResNet with PReLU.
Based on the ArcFace paper (InsightFace implementation).

iresnet50  : [3,  4, 14,  3] → ~43M params, ~170 MB fp32
iresnet100 : [3, 13, 30,  3] → ~65M params, ~260 MB fp32

These are TEACHER models — only used during training, never deployed.
They produce the supervision signal for MobileFaceNet (student).

Training target accuracy:
  iresnet50  → ~99.6% LFW
  iresnet100 → ~99.8% LFW

Reference: https://arxiv.org/abs/1801.07698
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Building blocks ───────────────────────────────────────────────────────────

class IBasicBlock(nn.Module):
    """
    Pre-activation residual block.
    BN → Conv3×3 → BN → PReLU → Conv3×3 → BN  (+shortcut)
    """
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1,
                 downsample=None):
        super().__init__()
        self.bn1        = nn.BatchNorm2d(in_planes)
        self.conv1      = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn2        = nn.BatchNorm2d(planes)
        self.prelu      = nn.PReLU(planes)
        self.conv2      = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn3        = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride     = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        return out + identity


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention (optional, adds ~0.1% LFW accuracy)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.se(x).view(x.size(0), x.size(1), 1, 1)
        return x * scale


# ── IResNet backbone ──────────────────────────────────────────────────────────

class IResNet(nn.Module):
    """
    IResNet face recognition backbone.
    Input : (B, 3, 112, 112), normalised to [-1, 1]
    Output: (B, embedding_size), L2-normalised

    Args:
        layers        : block count per stage, e.g. [3, 13, 30, 3] for IR-100
        embedding_size: output embedding dimension (default 512)
        use_se        : add Squeeze-Excitation blocks (small accuracy boost)
        dropout       : dropout before final linear (0.4 is standard)
    """

    def __init__(self, layers, embedding_size: int = 512,
                 use_se: bool = False, dropout: float = 0.4):
        super().__init__()
        self.in_planes = 64
        self.use_se    = use_se

        # Stem
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1   = nn.BatchNorm2d(64)
        self.prelu = nn.PReLU(64)

        # 4 residual stages
        self.layer1 = self._make_layer(64,  layers[0], stride=2)   # 56 → 28
        self.layer2 = self._make_layer(128, layers[1], stride=2)   # 28 → 14
        self.layer3 = self._make_layer(256, layers[2], stride=2)   # 14 →  7
        self.layer4 = self._make_layer(512, layers[3], stride=2)   #  7 →  4

        self.bn2     = nn.BatchNorm2d(512)
        self.dropout = nn.Dropout(p=dropout)
        self.flatten = nn.Flatten()
        self.fc      = nn.Linear(512 * 7 * 7, embedding_size, bias=False)  # 112→56→28→14→7
        self.bn3     = nn.BatchNorm1d(embedding_size)

        self._init_weights()

    def _make_layer(self, planes: int, num_blocks: int, stride: int):
        downsample = None
        if stride != 1 or self.in_planes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [IBasicBlock(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes
        for _ in range(1, num_blocks):
            block = IBasicBlock(self.in_planes, planes)
            layers.append(block)
            if self.use_se:
                layers.append(SEBlock(planes))
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.prelu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.bn2(x)
        x = self.dropout(x)
        x = self.flatten(x)
        x = self.fc(x)
        x = self.bn3(x)
        x = F.normalize(x, p=2, dim=1)
        return x


# ── Factory functions ─────────────────────────────────────────────────────────

def iresnet50(embedding_size: int = 512, use_se: bool = True, **kwargs) -> IResNet:
    """IR-50: 43M params | ~99.6% LFW | ~170 MB fp32. Faster to train."""
    return IResNet([3, 4, 14, 3], embedding_size=embedding_size, use_se=use_se, **kwargs)


def iresnet100(embedding_size: int = 512, use_se: bool = True, **kwargs) -> IResNet:
    """IR-100: 65M params | ~99.8% LFW | ~260 MB fp32. Best accuracy."""
    return IResNet([3, 13, 30, 3], embedding_size=embedding_size, use_se=use_se, **kwargs)


def get_teacher(size: str = "ir100", pretrained_path: str = None,
                embedding_size: int = 512) -> IResNet:
    assert size in ("ir50", "ir100"), "size must be 'ir50' or 'ir100'"
    model = iresnet100(embedding_size) if size == "ir100" else iresnet50(embedding_size)
    if pretrained_path:
        ckpt  = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state, strict=False)
        print(f"Loaded teacher from {pretrained_path}")
    return model


# ── Quick check ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    for name, fn in [("IR-50", iresnet50), ("IR-100", iresnet100)]:
        m      = fn()
        params = sum(p.numel() for p in m.parameters()) / 1e6
        dummy  = torch.randn(2, 3, 112, 112)
        out    = m(dummy)
        size_mb = sum(p.numel() * 4 for p in m.parameters()) / 1e6
        print(
            f"{name}: {params:.1f}M params | {size_mb:.0f} MB fp32 | "
            f"output {out.shape} | norm {out.norm(dim=1).mean():.4f}"
        )
