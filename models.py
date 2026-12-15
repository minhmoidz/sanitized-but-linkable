"""Sanitizers, inverter and verifier."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

from networks.GaussianSmoothing import GaussianSmoothing
from networks.UNet_PriCheXyNet import UNet
from networks.UNet_PrivacyNet import Unet2D_encoder


def load(net, path, device):
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


class Verifier(nn.Module):
    """Siamese ResNet-50. Two images with embeddings e1, e2 score w . |e1 - e2| + b."""

    def __init__(self):
        super().__init__()
        self.model = models.resnet50(weights=None)
        self.model.fc = nn.Linear(2048, 128)
        self.fc_end = nn.Linear(128, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        return torch.sigmoid(self.model((x.expand(-1, 3, -1, -1) - self.mean) / self.std))


class Inverter(nn.Module):
    """U-Net that adds a residual to the released image; 32 base channels, 64 for the wide inverter."""

    def __init__(self, channels):
        super().__init__()
        self.unet = UNet(1, 1, channels)

    def forward(self, x):
        return (x + self.unet(x)).clamp(0, 1)


class PriCheXyNet(nn.Module):
    """Warps the image with a learned, smoothed deformation field (mu = 0.01)."""

    def __init__(self, path, device):
        super().__init__()
        self.generator = load(UNet(1, 2, 32), path, device)
        self.smooth = GaussianSmoothing(channels=2, kernel_size=9, sigma=2).to(device)
        axis = torch.linspace(-1, 1, 256, device=device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.grid = torch.stack((x, y)).unsqueeze(0)

    def forward(self, x):
        grid = self.smooth(self.grid - 0.01 * self.generator(x)).permute(0, 2, 3, 1)
        return F.grid_sample(x, grid, padding_mode="border", align_corners=True)


def sanitizer(name, weights, device):
    if name == "prichexy_net":
        return PriCheXyNet(weights / "sanitizers/prichexy_net.pth", device)
    if name == "privacy_net":
        return load(Unet2D_encoder(1, 1, 16), weights / "sanitizers/privacy_net.pth", device)
    sigma = float(name.removeprefix("blur_"))
    return transforms.GaussianBlur(2 * math.ceil(3 * sigma) + 1, sigma)
