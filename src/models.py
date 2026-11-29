"""ResNet-18 encoder, SimCLR projection head, and linear classifier wrapper."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

FEAT_DIM = 512


def build_backbone(init: str = "random", simclr_ckpt: str | Path | None = None,
                   imagenet_weights_path: str | Path | None = None) -> nn.Module:
    """Return ResNet-18 with the final fc replaced by Identity (512-d output).

    init options:
        random   - He initialization
        imagenet - torchvision IMAGENET1K_V1 weights
        simclr   - pretrained weights loaded from simclr_ckpt
    """
    if init == "imagenet":
        if imagenet_weights_path:
            model = resnet18(weights=None)
            sd = torch.load(imagenet_weights_path, map_location="cpu")
            sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
            missing, unexpected = model.load_state_dict(sd, strict=False)
            bad = [k for k in list(missing) + list(unexpected) if not k.startswith("fc.")]
            if bad:
                raise RuntimeError(f"ImageNet weights do not match ResNet-18: {bad[:5]} ...")
        else:
            try:
                model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            except Exception as exc:
                raise RuntimeError(
                    "Could not download torchvision ResNet-18 ImageNet weights. Download\n"
                    "  https://download.pytorch.org/models/resnet18-f37072fd.pth\n"
                    "manually and pass --imagenet-weights-path <file>.") from exc
    elif init in ("random", "simclr"):
        model = resnet18(weights=None)
    else:
        raise ValueError(f"unknown init '{init}'")

    model.fc = nn.Identity()

    if init == "simclr":
        if simclr_ckpt is None:
            raise ValueError("init='simclr' requires simclr_ckpt")
        ckpt = torch.load(simclr_ckpt, map_location="cpu")
        model.load_state_dict(ckpt["backbone"] if "backbone" in ckpt else ckpt)
    return model


class ProjectionHead(nn.Module):
    """Two-layer MLP projection head used during SimCLR pretraining."""

    def __init__(self, in_dim: int = FEAT_DIM, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)


class SimCLRModel(nn.Module):
    def __init__(self, hidden_dim: int = 2048, out_dim: int = 128):
        super().__init__()
        self.backbone = build_backbone("random")
        self.head = ProjectionHead(FEAT_DIM, hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class Classifier(nn.Module):
    def __init__(self, backbone: nn.Module, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.fc = nn.Linear(FEAT_DIM, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        h = self.backbone(x)
        logits = self.fc(h)
        return (logits, h) if return_features else logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
