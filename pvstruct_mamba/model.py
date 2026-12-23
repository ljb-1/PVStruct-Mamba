"""Standalone PyTorch interface with MMSegmentation-compatible state keys."""

from torch import nn
from torch.nn import functional as F

from .decoder import ProgressiveDecoder
from .encoder import PVStructEncoder


class PVStructMamba(nn.Module):
    """Map normalized NCHW RGB tiles to two logits at the input resolution.

    Channel 0 is background and channel 1 is PV. Neither softmax nor
    image normalization is applied inside the network.
    """

    def __init__(self, hv_kernel_size=5, p1_with_refine=True, return_p1_scheduler=False):
        super().__init__()
        self.backbone = PVStructEncoder(hv_kernel_size=hv_kernel_size)
        self.decode_head = ProgressiveDecoder(p1_with_refine, return_p1_scheduler)

    def forward(self, x):
        logits = self.decode_head(self.backbone(x))
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
