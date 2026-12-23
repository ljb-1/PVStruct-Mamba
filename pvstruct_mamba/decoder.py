"""Progressive structure-aware decoder shared by PyTorch and MMSegmentation."""

import torch
from torch import nn
from torch.nn.functional import interpolate as resize


class ConvBNAct(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 padding=1,
                 dilation=1,
                 groups=1,
                 bias=False,
                 norm=True,
                 act=True):
        super().__init__()
        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias)
        ]
        if norm:
            layers.append(nn.BatchNorm2d(out_channels))
        if act:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DWConvBNAct(nn.Module):
    def __init__(self,
                 channels,
                 kernel_size=3,
                 stride=1,
                 padding=1,
                 dilation=1,
                 bias=False,
                 norm=True,
                 act=True):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=channels,
                bias=bias),
            nn.BatchNorm2d(channels) if norm else nn.Identity(),
            nn.ReLU(inplace=True) if act else nn.Identity(),
        )

    def forward(self, x):
        return self.block(x)


class ChannelAlign(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.proj = ConvBNAct(
            in_channels,
            out_channels,
            kernel_size=1,
            padding=0,
            bias=False)

    def forward(self, x):
        return self.proj(x)


class SemanticGuidedFusion(nn.Module):
    """SGF. The aligned F4 feature guides F3."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )

        self.refine = nn.Sequential(
            DWConvBNAct(channels, kernel_size=3, padding=1),
            ConvBNAct(channels, channels, kernel_size=1, padding=0)
        )

    def forward(self, high_feat, low_feat, return_scheduler=False):
        high_feat_up = high_feat
        if high_feat_up.shape[-2:] != low_feat.shape[-2:]:
            high_feat_up = resize(
                high_feat_up,
                size=low_feat.shape[2:],
                mode='bilinear',
                align_corners=False
            )

        fusion_feat = high_feat_up + low_feat
        gate = self.gate(fusion_feat)

        guided_high = gate * high_feat_up
        out_before_refine = low_feat + guided_high
        out = self.refine(out_before_refine)

        if return_scheduler:
            vis_dict = {
                'high_feat_up': high_feat_up.detach(),
                'low_feat': low_feat.detach(),
                'fusion_feat': fusion_feat.detach(),
                'gate': gate.detach(),
                'guided_high': guided_high.detach(),
                'out_before_refine': out_before_refine.detach(),
                'out_after_refine': out.detach(),

                'fusion_energy': fusion_feat.abs().mean(dim=1, keepdim=True).detach(),
                'gate_energy': gate.abs().mean(dim=1, keepdim=True).detach(),
                'guided_high_energy': guided_high.abs().mean(dim=1, keepdim=True).detach(),
                'out_energy': out.abs().mean(dim=1, keepdim=True).detach(),
            }
            return out, vis_dict

        return out


class SelectiveFusion(nn.Module):
    """SF. Gates are predicted from the sum and applied to the upsampled branch."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 16)

        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )

        self.refine = nn.Sequential(
            DWConvBNAct(channels, kernel_size=3, padding=1),
            ConvBNAct(channels, channels, kernel_size=1, padding=0)
        )

    def forward(self, high_feat, low_feat, return_scheduler=False):
        high_feat_up = high_feat
        if high_feat_up.shape[-2:] != low_feat.shape[-2:]:
            high_feat_up = resize(
                high_feat_up,
                size=low_feat.shape[2:],
                mode='bilinear',
                align_corners=False
            )

        fusion_feat = high_feat_up + low_feat

        g_c = self.channel_gate(fusion_feat)   # [B, C, 1, 1]
        g_s = self.spatial_gate(fusion_feat)   # [B, C, H, W]

        guided_high = high_feat_up * g_c * g_s
        out_before_refine = low_feat + guided_high
        out = self.refine(out_before_refine)

        if return_scheduler:
            vis_dict = {
                'high_feat_up': high_feat_up.detach(),
                'low_feat': low_feat.detach(),
                'fusion_feat': fusion_feat.detach(),
                'g_c': g_c.detach(),
                'g_s': g_s.detach(),
                'guided_high': guided_high.detach(),
                'out_before_refine': out_before_refine.detach(),
                'out_after_refine': out.detach(),

                'fusion_energy': fusion_feat.abs().mean(dim=1, keepdim=True).detach(),
                'channel_gate_energy': g_c.abs().mean(dim=1, keepdim=True).detach(),
                'spatial_gate_energy': g_s.abs().mean(dim=1, keepdim=True).detach(),
                'guided_high_energy': guided_high.abs().mean(dim=1, keepdim=True).detach(),
                'out_energy': out.abs().mean(dim=1, keepdim=True).detach(),
            }
            return out, vis_dict

        return out


class AdaptiveP1Participation(nn.Module):
    """DAP. Inject a scaled, gated detail projection at stride four."""

    def __init__(self,
                 main_channels,
                 p1_channels,
                 reduction=4,
                 init_scale=0.5,
                 with_refine=True):
        super().__init__()

        hidden = max(main_channels // reduction, 16)
        self.with_refine = with_refine

        self.p1_proj = nn.Sequential(
            nn.Conv2d(p1_channels, main_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(main_channels),
            nn.ReLU(inplace=True)
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(main_channels * 2, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True)
        )

        self.channel_scheduler = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, main_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.spatial_scheduler = nn.Sequential(
            nn.Conv2d(hidden, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

        self.detail_proj = nn.Sequential(
            nn.Conv2d(hidden, main_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(main_channels),
            nn.ReLU(inplace=True)
        )

        if self.with_refine:
            self.refine = nn.Sequential(
                DWConvBNAct(main_channels, kernel_size=3, padding=1),
                ConvBNAct(main_channels, main_channels, kernel_size=1, padding=0)
            )

        self.global_scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))

    def forward(self, p1, main_feat, return_scheduler=False):
        p1_proj = self.p1_proj(p1)

        if p1_proj.shape[-2:] != main_feat.shape[-2:]:
            p1_proj = resize(
                p1_proj,
                size=main_feat.shape[2:],
                mode='bilinear',
                align_corners=False
            )

        fusion_cat = torch.cat([p1_proj, main_feat], dim=1)
        fusion_feat = self.fuse(fusion_cat)

        w_channel = self.channel_scheduler(fusion_feat)   # [B, C, 1, 1]
        w_spatial = self.spatial_scheduler(fusion_feat)   # [B, 1, H, W]

        detail_raw = self.detail_proj(fusion_feat)        # [B, C, H, W]
        detail_scaled = self.global_scale * w_channel * w_spatial * detail_raw

        out = main_feat + detail_scaled

        if self.with_refine:
            out = self.refine(out)

        if return_scheduler:
            vis_dict = {
                'p1_proj': p1_proj.detach(),
                'fusion_feat': fusion_feat.detach(),
                'w_channel': w_channel.detach(),
                'w_spatial': w_spatial.detach(),
                'detail_raw': detail_raw.detach(),
                'detail_scaled': detail_scaled.detach(),
                'detail_energy': detail_scaled.abs().mean(dim=1, keepdim=True).detach(),
                'fusion_energy': fusion_feat.abs().mean(dim=1, keepdim=True).detach(),
                'p1_proj_energy': p1_proj.abs().mean(dim=1, keepdim=True).detach(),
                'global_scale': self.global_scale.detach().clone()
            }
            return out, vis_dict

        return out


class DecoderLayers:
    """Use the original layer names under decode_head for strict loading."""

    def _build_layers(self, in_channels, channels, p1_reduction, p1_init_scale,
                      p1_with_refine, return_p1_scheduler):
        c1, c2, c3, c4 = in_channels
        self.return_p1_scheduler = return_p1_scheduler
        self.align_p2 = ChannelAlign(c2, channels)
        self.align_p3 = ChannelAlign(c3, channels)
        self.align_p4 = ChannelAlign(c4, channels)
        self.sgf_43 = SemanticGuidedFusion(channels)
        self.sff_32 = SelectiveFusion(channels)
        self.adaptive_p1 = AdaptiveP1Participation(
            channels, c1, reduction=p1_reduction, init_scale=p1_init_scale,
            with_refine=p1_with_refine)
        self.pre_seg = nn.Sequential(
            ConvBNAct(channels, channels),
            nn.Dropout2d(self.dropout_ratio)
        )

    def _decode(self, features):
        p1, p2, p3, p4 = features
        p2, p3, p4 = self.align_p2(p2), self.align_p3(p3), self.align_p4(p4)
        if self.return_p1_scheduler and not self.training:
            f43, sgf = self.sgf_43(p4, p3, return_scheduler=True)
            main, sf = self.sff_32(f43, p2, return_scheduler=True)
            out, app = self.adaptive_p1(p1, main, return_scheduler=True)
            self._last_scheduler = dict(
                sgf=sgf, sf=sf, app=app,
                main=dict(p2_aligned=p2.detach(), p3_aligned=p3.detach(),
                          p4_aligned=p4.detach(), f43=f43.detach(), f_main=main.detach()))
        else:
            f43 = self.sgf_43(p4, p3)
            main = self.sff_32(f43, p2)
            out = self.adaptive_p1(p1, main)
        return self.pre_seg(out)


class ProgressiveDecoder(DecoderLayers, nn.Module):
    """PyTorch equivalent of the segmentation head with two output logits."""

    def __init__(self, p1_with_refine=True, return_p1_scheduler=False):
        super().__init__()
        self.dropout_ratio = 0.1
        self.conv_seg = nn.Conv2d(128, 2, 1)
        self.dropout = nn.Dropout2d(self.dropout_ratio)
        self._build_layers((32, 64, 128, 256), 128, 4, 1.0, p1_with_refine,
                           return_p1_scheduler)

    def forward(self, features):
        # Both pre_seg and BaseDecodeHead.cls_seg apply dropout in training.
        return self.conv_seg(self.dropout(self._decode(features)))
