"""MMSegmentation registrations. Import only in an OpenMMLab environment."""

from mmseg.datasets import BaseSegDataset
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.registry import DATASETS, MODELS

from .decoder import DecoderLayers
from .encoder import PVStructEncoder


MODELS.register_module(name=["PVStructEncoder", "PV_MambaNet_HVStruct_2282_hvks"],
                       module=PVStructEncoder)


@MODELS.register_module(name=["PVStructHead", "PVAPPDecoderHead_abalation"])
class PVStructHead(DecoderLayers, BaseDecodeHead):
    """Complete SGF -> SF -> DAP path using MMSegmentation losses and prediction."""

    def __init__(self, decoder_channels=128, p1_reduction=4, p1_with_refine=True,
                 p1_init_scale=1.0, return_p1_scheduler=False, fusion43_type="sgf",
                 fusion32_type="sf", use_adaptive_p1=True, **kwargs):
        super().__init__(input_transform="multiple_select", **kwargs)
        if (fusion43_type, fusion32_type, use_adaptive_p1) != ("sgf", "sf", True):
            raise ValueError("This release includes the complete SGF + SF + DAP decoder only")
        if decoder_channels != self.channels:
            raise ValueError("decoder_channels and channels must match")
        self._build_layers(self.in_channels, decoder_channels, p1_reduction,
                           p1_init_scale, p1_with_refine, return_p1_scheduler)

    def forward(self, inputs):
        return self.cls_seg(self._decode(self._transform_inputs(inputs)))


@DATASETS.register_module()
class PVTileDataset(BaseSegDataset):
    """Paired RGB and single-channel label tiles with matching stems."""

    METAINFO = dict(classes=("background", "PV"), palette=[[0, 0, 0], [255, 255, 255]])

    def __init__(self, img_suffix=".tif", seg_map_suffix=".tif", **kwargs):
        super().__init__(img_suffix=img_suffix, seg_map_suffix=seg_map_suffix,
                         reduce_zero_label=False, **kwargs)
