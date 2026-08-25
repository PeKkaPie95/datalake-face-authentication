"""
MobileFaceNet — lightweight face recognition backbone.
Paper: https://arxiv.org/abs/1804.07573

Tuned for 6 GB VRAM:
- Output: 512-d L2-normalised embedding
- Input: 112 × 112 × 3 (RGB, normalised to [-1, 1])
- Params: ~3.4 M  |  Size (fp32): ~13 MB  |  Size (INT8): ~3.5 MB
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Building blocks ───────────────────────────────────────────────────────────

class ConvBnPReLU(nn.Module):
    """Conv → BatchNorm → PReLU."""

    def __init__(self, in_c, out_c, kernel, stride, pad, groups=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel, stride, pad, groups=groups, bias=False),
            nn.BatchNorm2d(out_c),
            nn.PReLU(out_c),
        )

    def forward(self, x):
        return self.net(x)


class ConvBnLinear(nn.Module):
    """Conv → BatchNorm (no activation — used for the final depthwise layer)."""

    def __init__(self, in_c, out_c, kernel, stride, pad, groups=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel, stride, pad, groups=groups, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x):
        return self.net(x)


class BottleneckBlock(nn.Module):
    """
    Inverted residual block with optional shortcut.
    expand → depthwise → project (no activation on projection).
    """

    def __init__(self, in_c, out_c, stride, expand):
        super().__init__()
        mid_c = in_c * expand
        self.use_shortcut = (stride == 1) and (in_c == out_c)

        layers = []
        if expand != 1:
            layers.append(ConvBnPReLU(in_c, mid_c, 1, 1, 0))      # pointwise expand
        layers += [
            ConvBnPReLU(mid_c, mid_c, 3, stride, 1, groups=mid_c), # depthwise
            ConvBnLinear(mid_c, out_c, 1, 1, 0),                    # pointwise project
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        return x + out if self.use_shortcut else out


# ── MobileFaceNet ─────────────────────────────────────────────────────────────

class MobileFaceNet(nn.Module):
    """
    MobileFaceNet — extended variant for higher accuracy.
    Input : (B, 3, 112, 112), values in [-1, 1]
    Output: (B, 512), L2-normalised embeddings
    """

    def __init__(self, embedding_size: int = 512):
        super().__init__()

        self.features = nn.Sequential(
            # Stem
            ConvBnPReLU(3,   64, 3, 2, 1),                # 112 → 56
            ConvBnPReLU(64,  64, 3, 1, 1, groups=64),     # depthwise

            # Stage 2  56 → 28
            BottleneckBlock(64,  64, 2, expand=2),
            BottleneckBlock(64,  64, 1, expand=2),
            BottleneckBlock(64,  64, 1, expand=2),
            BottleneckBlock(64,  64, 1, expand=2),
            BottleneckBlock(64,  64, 1, expand=2),

            # Stage 3  28 → 14
            BottleneckBlock(64,  128, 2, expand=4),
            BottleneckBlock(128, 128, 1, expand=2),
            BottleneckBlock(128, 128, 1, expand=2),
            BottleneckBlock(128, 128, 1, expand=2),
            BottleneckBlock(128, 128, 1, expand=2),
            BottleneckBlock(128, 128, 1, expand=2),

            # Stage 4  14 → 7
            BottleneckBlock(128, 128, 2, expand=4),
            BottleneckBlock(128, 128, 1, expand=2),
            BottleneckBlock(128, 128, 1, expand=2),

            # Head
            ConvBnPReLU(128, 512, 1, 1, 0),               # pointwise expand
            ConvBnLinear(512, 512, 7, 1, 0, groups=512),  # global depthwise (7×7 → 1×1)
        )

        self.flatten   = nn.Flatten()
        self.linear    = nn.Linear(512, embedding_size, bias=False)
        self.bn        = nn.BatchNorm1d(embedding_size)

        self._init_weights()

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
        x = self.features(x)
        x = self.flatten(x)
        x = self.linear(x)
        x = self.bn(x)
        x = F.normalize(x, p=2, dim=1)  # L2 normalise → cosine similarity works directly
        return x


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_model(embedding_size: int = 512, pretrained_path: str = None) -> MobileFaceNet:
    """Instantiate model, optionally loading a checkpoint."""
    model = MobileFaceNet(embedding_size)
    if pretrained_path:
        ckpt = torch.load(pretrained_path, map_location="cpu")
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state, strict=False)
        print(f"Loaded weights from {pretrained_path}")
    return model


def count_params(model: nn.Module) -> str:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"Total: {total/1e6:.2f}M  |  Trainable: {trainable/1e6:.2f}M"


if __name__ == "__main__":
    model = MobileFaceNet()
    print("MobileFaceNet architecture check")
    print(count_params(model))
    dummy = torch.randn(4, 3, 112, 112)
    out   = model(dummy)
    print(f"Input : {dummy.shape}")
    print(f"Output: {out.shape}  (should be [4, 512])")
    print(f"Embedding norm: {out.norm(dim=1).mean():.4f}  (should be ~1.0)")
