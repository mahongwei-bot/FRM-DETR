# Ultralytics YOLO, AGPL-3.0 license
# FRM-DETR release: extracted the C2f_RMBC block from the original module.

import torch.nn as nn

from ultralytics.nn.modules.block import C2f
from .PlainUSR import RepMBConv


class Bottleneck_RepMBConv(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        self.cv1 = RepMBConv(c1)
        self.cv2 = RepMBConv(c2)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class C2f_RMBC(C2f):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(Bottleneck_RepMBConv(self.c, self.c, shortcut, g) for _ in range(n))
