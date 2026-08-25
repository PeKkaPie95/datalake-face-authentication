"""
ArcFace loss (Additive Angular Margin Loss).
Paper: https://arxiv.org/abs/1801.07698

Adds an angular margin of m=0.5 to the target class angle,
making the decision boundary more discriminative.
Scale s=64 compensates for the smaller cosine values after margin.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    """
    ArcFace head + loss combined.

    Usage:
        head = ArcFaceLoss(num_classes=9131, embedding_size=512)
        loss = head(embeddings, labels)

    Args:
        num_classes   : total number of identities in training set
        embedding_size: must match MobileFaceNet output (default 512)
        margin        : angular margin in radians (0.5 ≈ 28.6°)
        scale         : feature scale / temperature (default 64)
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int = 512,
        margin: float = 0.5,
        scale: float = 64.0,
    ):
        super().__init__()
        self.margin        = margin
        self.scale         = scale
        self.num_classes   = num_classes
        self.embedding_size = embedding_size

        # Learnable class centres — shape (num_classes, embedding_size)
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)

        # Precompute constants
        self.cos_m = math.cos(margin)   #  cos(m)
        self.sin_m = math.sin(margin)   #  sin(m)
        self.th    = math.cos(math.pi - margin)   # cos(π - m)
        self.mm    = math.sin(math.pi - margin) * margin  # sin(π-m)*m

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: (B, embedding_size), already L2-normalised
            labels    : (B,) long tensor of class indices
        Returns:
            scalar cross-entropy loss
        """
        # Cosine similarity between embeddings and normalised class weights
        cosine = F.linear(embeddings, F.normalize(self.weight))  # (B, num_classes)
        cosine = cosine.clamp(-1 + 1e-7, 1 - 1e-7)

        # cos(θ + m) = cos θ · cos m − sin θ · sin m
        sine          = torch.sqrt(1.0 - cosine ** 2)
        phi           = cosine * self.cos_m - sine * self.sin_m

        # When θ + m > π (i.e., cosine < cos(π-m)), fall back to cos(θ) - m·sin(π-m)
        # to keep the margin monotonically decreasing
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # Apply margin only to the target class
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)

        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output = output * self.scale

        return F.cross_entropy(output, labels)


class CosFaceLoss(nn.Module):
    """
    CosFace (Large Margin Cosine Loss) — simpler alternative to ArcFace.
    Use if ArcFace training is unstable.
    margin=0.35, scale=64 are typical values.
    """

    def __init__(self, num_classes: int, embedding_size: int = 512,
                 margin: float = 0.35, scale: float = 64.0):
        super().__init__()
        self.margin = margin
        self.scale  = scale
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine  = F.linear(embeddings, F.normalize(self.weight))
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1.0)
        output  = self.scale * (cosine - one_hot * self.margin)
        return F.cross_entropy(output, labels)


if __name__ == "__main__":
    # Quick unit test
    B, EMB, N = 8, 512, 100
    emb    = F.normalize(torch.randn(B, EMB))
    labels = torch.randint(0, N, (B,))

    arc = ArcFaceLoss(num_classes=N, embedding_size=EMB)
    cos = CosFaceLoss(num_classes=N, embedding_size=EMB)

    loss_arc = arc(emb, labels)
    loss_cos = cos(emb, labels)
    print(f"ArcFace loss: {loss_arc.item():.4f}")
    print(f"CosFace loss: {loss_cos.item():.4f}")
    print("Loss functions OK")
