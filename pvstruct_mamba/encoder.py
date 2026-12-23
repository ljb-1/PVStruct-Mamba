"""Structure-aware Mamba encoder. Module names match the training checkpoints."""

import torch
from torch import nn

from .ss2d import LayerNorm2d, SS2D


def _conv_bn_act(c_in, c_out, kernel=1, stride=1, activation=nn.SiLU):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        activation(),
    )


class DirectionalBranch(nn.Module):
    """Depthwise filtering along one axis followed by spatial refinement."""

    def __init__(self, dim, kernel):
        super().__init__()
        self.in_proj = _conv_bn_act(dim, dim)
        self.dw = nn.Conv2d(dim, dim, kernel, padding=tuple(k // 2 for k in kernel),
                            groups=dim, bias=False)
        self.pw = _conv_bn_act(dim, dim)
        self.out_proj = _conv_bn_act(dim, dim, 3)

    def forward(self, x):
        return self.out_proj(self.pw(self.dw(self.in_proj(x))))


class HVStructSSM(nn.Module):
    """Global state-space branch, orthogonal branches and adaptive fusion."""

    def __init__(self, dim, hv_kernel_size):
        super().__init__()
        self.ssm_branch = SS2D(dim)
        self.h_branch = DirectionalBranch(dim, (1, hv_kernel_size))
        self.v_branch = DirectionalBranch(dim, (hv_kernel_size, 1))
        self.fuse_gate = _conv_bn_act(3 * dim, dim, activation=nn.Sigmoid)
        self.fuse_proj = _conv_bn_act(3 * dim, dim)
        self.out_proj = _conv_bn_act(dim, dim, 3)

    def forward(self, x):
        features = torch.cat((self.ssm_branch(x), self.h_branch(x), self.v_branch(x)), dim=1)
        return self.out_proj(self.fuse_gate(features) * self.fuse_proj(features))


class LightFFN(nn.Module):
    """Channel-first light_FFN_Fusion with expansion ratio 2 and dropout 0."""

    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, 2 * dim, 1)
        self.dwconv = nn.Conv2d(2 * dim, 2 * dim, 3, padding=1, groups=2 * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(2 * dim, dim, 1)

    def forward(self, x):
        return self.fc2(self.act(self.dwconv(self.fc1(x))))


class HVStructMambaBlock(nn.Module):
    def __init__(self, dim, hv_kernel_size):
        super().__init__()
        self.norm = LayerNorm2d(dim)
        self.op = HVStructSSM(dim, hv_kernel_size)
        self.norm2 = LayerNorm2d(dim)
        self.mlp = LightFFN(dim)

    def forward(self, x):
        x = x + self.op(self.norm(x))
        return x + self.mlp(self.norm2(x))


class PVStructEncoder(nn.Module):
    """Return F1 through F4 at strides 2, 4, 8 and 16."""

    def __init__(self, hv_kernel_size=5, dims=(32, 64, 128, 256),
                 depths=(2, 2, 4, 2)):
        super().__init__()
        if len(dims) != 4 or len(depths) != 4 or min(depths) < 1:
            raise ValueError("Expected four channel widths and four positive depths")
        if hv_kernel_size < 1 or hv_kernel_size % 2 == 0:
            raise ValueError("hv_kernel_size must be positive and odd")
        previous = 3
        for i, (dim, depth) in enumerate(zip(dims, depths), 1):
            down = _conv_bn_act(previous, dim, 3, stride=2, activation=nn.ReLU)
            setattr(self, "stem" if i == 1 else f"down{i}", down)
            stage = nn.Sequential(*(HVStructMambaBlock(dim, hv_kernel_size) for _ in range(depth)))
            setattr(self, f"stage{i}", stage)
            previous = dim

    def forward(self, x):
        p1 = self.stage1(self.stem(x))
        p2 = self.stage2(self.down2(p1))
        p3 = self.stage3(self.down3(p2))
        p4 = self.stage4(self.down4(p3))
        return p1, p2, p3, p4
