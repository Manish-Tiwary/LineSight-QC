"""Train a segmenter or a patch-distance anomaly model and export its score map."""
import argparse
import inspect
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools.dataset_manifest import load_manifest


def paths(folder):
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in {".png", ".bmp", ".jpg", ".jpeg", ".tif"})


def tensor(path, mask=False):
    a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if a is None:
        raise ValueError(f"Unreadable image {path}")
    a = cv2.resize(a, (256, 160), interpolation=cv2.INTER_NEAREST if mask else cv2.INTER_AREA)
    return torch.from_numpy((a > 0).astype("float32") if mask else a.astype("float32") / 255)[None]


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = block(1, 16)
        self.middle = block(16, 32)
        self.dec = block(48, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        skip = self.enc(x)
        deep = self.middle(F.max_pool2d(skip, 2))
        return torch.sigmoid(self.out(self.dec(torch.cat([skip, F.interpolate(deep, scale_factor=2)], dim=1))))


class PatchDistance(nn.Module):
    """Nearest normal patch in a compact bank of grayscale descriptors."""
    def __init__(self, bank):
        super().__init__()
        self.register_buffer("bank", bank)

    @staticmethod
    def features(x):
        return F.unfold(F.avg_pool2d(x, 2), 3, padding=1, stride=2).transpose(1, 2)

    def forward(self, x):
        f = self.features(x)
        distances = (f ** 2).sum(-1, keepdim=True) + (self.bank ** 2).sum(-1) - 2 * (f @ self.bank.T)
        scores = distances.clamp_min(0).min(-1).values.sqrt().reshape(-1, 1, 40, 64)
        return F.interpolate(scores, scale_factor=4, mode="bilinear", align_corners=False)


def train():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["patch", "unet"])
    parser.add_argument("images")
    parser.add_argument("output")
    parser.add_argument("--masks", help="Mirrored image tree with PNG masks, including empty normal masks")
    parser.add_argument("--manifest", type=Path, help="Train only on the manifest train split")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    torch.manual_seed(17)
    files = paths(args.images)
    if args.manifest:
        manifest, _ = load_manifest(args.manifest)
        training = [sample for sample in manifest["samples"] if sample["split"] == "train"]
        if args.mode == "patch" and any(sample["defect"] != "good" for sample in training):
            parser.error("Patch training requires only normal train images")
        files = [args.manifest.resolve().parent / sample["image"] for sample in training]
        args.images = Path(args.images).resolve()
    if not files:
        parser.error("Image directory is empty")
    if args.mode == "patch":
        bank = []
        for file in files:
            desc = PatchDistance.features(tensor(file)[None])[0]
            bank.append(desc[torch.randperm(len(desc))[:64]])
        bank = torch.cat(bank)
        model = PatchDistance(bank[torch.randperm(len(bank))[:512]])
    else:
        if not args.masks or args.epochs < 1:
            parser.error("U-Net requires masks and at least one epoch")
        model = UNet()
        opt = torch.optim.Adam(model.parameters(), lr=.001)
        for epoch in range(args.epochs):
            for idx in torch.randperm(len(files)):
                file = files[idx]
                target = tensor(Path(args.masks) / file.relative_to(args.images).with_suffix(".png"), True)[None]
                pred = model(tensor(file)[None])
                dice = (2 * (pred * target).sum() + 1) / (pred.sum() + target.sum() + 1)
                loss = F.binary_cross_entropy(pred, target) + 1 - dice
                opt.zero_grad()
                loss.backward()
                opt.step()
            print(f"Epoch {epoch + 1}/{args.epochs}", flush=True)
    export_options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(model.eval(), torch.zeros(1, 1, 160, 256), args.output,
                      input_names=["image"], output_names=["map"], opset_version=17, **export_options)


if __name__ == "__main__":
    train()
