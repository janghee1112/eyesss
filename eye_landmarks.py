"""Eye-corner model shared by the demo and the coordinate training experiment."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18


ROOT = Path(__file__).resolve().parent
BACKBONE_WEIGHTS = ROOT / "models/resnet18-f37072fd.pth"
FRAME_SIZE = (405, 720)
MODEL_SIZE = (160, 288)
POINTS = ("image_left_outer", "image_left_inner", "image_right_inner", "image_right_outer")


class EyeLandmarker(nn.Module):
    """A frozen ResNet-18 encoder and a supervised four-channel heatmap head."""

    def __init__(self):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.load_state_dict(torch.load(BACKBONE_WEIGHTS, map_location="cpu", weights_only=True))
        self.encoder.fc = nn.Identity()
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        self.projections = nn.ModuleList(nn.Conv2d(c, 16, 1) for c in (64, 128, 256, 512))
        self.fusion = nn.Sequential(
            nn.Conv2d(64, 24, 3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, len(POINTS), 1),
        )

    def encode(self, images):
        net = self.encoder
        features = net.maxpool(net.relu(net.bn1(net.conv1(images))))
        outputs = []
        for layer in (net.layer1, net.layer2, net.layer3, net.layer4):
            features = layer(features)
            outputs.append(features)
        return outputs

    def heatmaps(self, features):
        shape = features[0].shape[-2:]
        levels = [projection(level) for projection, level in zip(self.projections, features)]
        aligned = [levels[0], *[F.interpolate(level, shape, mode="bilinear", align_corners=False)
                                for level in levels[1:]]]
        return self.fusion(torch.cat(aligned, dim=1))

    def forward(self, images):
        return self.heatmaps(self.encode(images))


def image_batch(images):
    arrays = [np.asarray(img.resize(MODEL_SIZE, Image.Resampling.BILINEAR)) for img in images]
    values = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float().div_(255)
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return (values - mean) / std


def decode_heatmaps(heatmaps):
    """Use a local weighted average around a peak rather than rounding to a cell."""
    height, width = heatmaps.shape[-2:]
    result = []
    for sample in heatmaps.detach().cpu().numpy():
        points = []
        for channel in sample:
            cy, cx = np.unravel_index(channel.argmax(), channel.shape)
            y0, y1 = max(0, cy - 2), min(height, cy + 3)
            x0, x1 = max(0, cx - 2), min(width, cx + 3)
            patch = channel[y0:y1, x0:x1]
            weight = np.exp(patch - patch.max())
            weight /= weight.sum()
            x = weight.sum(axis=0) @ np.arange(x0, x1)
            y = weight.sum(axis=1) @ np.arange(y0, y1)
            points.append([x * FRAME_SIZE[0] / width, y * FRAME_SIZE[1] / height])
        result.append(points)
    return np.asarray(result, dtype=np.float32)


def eye_centers(points):
    return points.reshape(2, 2, 2).mean(axis=1)


