"""CSRNet architecture (Li, Zhang & Chen, CVPR 2018).

Frontend: first 10 conv layers of VGG-16 (up to conv4_3), 3 max-pools -> 1/8
spatial downsample, initialized from ImageNet pretrained weights.
Backend: 6 dilated 3x3 convolutions (dilation=2) that enlarge the receptive
field without further downsampling the feature map.
Output: 1x1 conv collapsing to a single-channel density map, same spatial
resolution as the frontend output (H/8, W/8), matching the ground-truth
density maps produced by the preprocessing pipeline.
"""
from __future__ import annotations

import torch
import torch.nn as nn

try:
    from torchvision import models
    from torchvision.models import VGG16_Weights
    _HAS_TORCHVISION = True
except ImportError:  # pragma: no cover - torchvision always expected at runtime
    _HAS_TORCHVISION = False


FRONTEND_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512]
BACKEND_CFG = [512, 512, 512, 256, 128, 64]


def make_layers(cfg, in_channels=3, batch_norm=False, dilation=False):
    d_rate = 2 if dilation else 1
    layers = []
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            continue
        conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=d_rate, dilation=d_rate)
        if batch_norm:
            layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
        else:
            layers += [conv2d, nn.ReLU(inplace=True)]
        in_channels = v
    return nn.Sequential(*layers)


class CSRNet(nn.Module):
    def __init__(self, load_vgg_weights: bool = True):
        super().__init__()
        self.seen = 0
        self.frontend = make_layers(FRONTEND_CFG)
        self.backend = make_layers(BACKEND_CFG, in_channels=512, dilation=True)
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)

        self._initialize_weights()
        if load_vgg_weights:
            self._load_vgg16_frontend()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _load_vgg16_frontend(self):
        if not _HAS_TORCHVISION:
            return
        vgg = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        vgg_items = list(vgg.features.state_dict().items())
        frontend_dict = self.frontend.state_dict()
        for i, key in enumerate(frontend_dict.keys()):
            frontend_dict[key] = vgg_items[i][1]
        self.frontend.load_state_dict(frontend_dict)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = CSRNet(load_vgg_weights=False)
    dummy = torch.randn(1, 3, 384, 512)
    out = model(dummy)
    print("input :", tuple(dummy.shape))
    print("output:", tuple(out.shape))
    print("params:", count_parameters(model))
