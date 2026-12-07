"""Run independent forward passes through the released FRM-DETR modules."""

import torch

from modules.block import C2f_RMBC
from modules.gcconv import GCConv
from modules.PlainUSR import RepMBConv
from modules.transformer import TransformerEncoderLayer_FogMALA


def main():
    x = torch.randn(1, 32, 12, 16)
    examples = (
        RepMBConv(32),
        C2f_RMBC(32, 32),
        GCConv(32, 48, stride=2),
        TransformerEncoderLayer_FogMALA(32, cm=64, num_heads=4),
    )

    with torch.inference_mode():
        for layer in examples:
            output = layer.eval()(x)
            print(f"{type(layer).__name__} {tuple(x.shape)} -> {tuple(output.shape)}")


if __name__ == "__main__":
    main()
