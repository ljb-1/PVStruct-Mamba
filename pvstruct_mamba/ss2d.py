"""Channel-first SS2D, specialized from VMamba's v05_noz implementation.

Original VMamba code copyright (c) 2024 MzeroMiko. See licenses/VMamba.txt.
Keeps the grouped projections, parameter layout and initialization order.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .scan import cross_merge, cross_scan, selective_scan


class Linear2d(nn.Linear):
    def forward(self, x):
        return F.conv2d(x, self.weight[:, :, None, None], self.bias)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        key = prefix + "weight"
        if key in state_dict and state_dict[key].shape == (*self.weight.shape, 1, 1):
            state_dict[key] = state_dict[key].view_as(self.weight)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def _dt_projection(rank, dim):
    proj = nn.Linear(rank, dim)
    nn.init.uniform_(proj.weight, -rank ** -0.5, rank ** -0.5)
    dt = torch.exp(torch.rand(dim) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
    with torch.no_grad():
        proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
    return proj


class SS2D(nn.Module):
    """Four directions, expansion ratio 1, no separate z projection."""

    def __init__(self, dim, d_state=16):
        super().__init__()
        self.d_state = d_state
        self.dt_rank = math.ceil(dim / 16)
        self.out_norm = LayerNorm2d(dim)
        self.in_proj = Linear2d(dim, dim, bias=False)
        self.act = nn.SiLU()
        self.conv2d = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        projections = [nn.Linear(dim, self.dt_rank + 2 * d_state, bias=False)
                       for _ in range(4)]
        self.x_proj_weight = nn.Parameter(torch.stack([p.weight for p in projections]))
        self.out_proj = Linear2d(dim, dim, bias=False)
        time_projs = [_dt_projection(self.dt_rank, dim) for _ in range(4)]
        transitions = torch.arange(1, d_state + 1, dtype=torch.float32).log()
        self.A_logs = nn.Parameter(transitions.repeat(4 * dim, 1))
        self.Ds = nn.Parameter(torch.ones(4 * dim))
        self.A_logs._no_weight_decay = self.Ds._no_weight_decay = True
        self.dt_projs_weight = nn.Parameter(torch.stack([p.weight for p in time_projs]))
        self.dt_projs_bias = nn.Parameter(torch.stack([p.bias for p in time_projs]))

    def forward(self, x):
        x = self.act(self.conv2d(self.in_proj(x)))
        batch, dim, h, w = x.shape
        length = h * w
        xs = cross_scan(x).reshape(batch, 4 * dim, length)
        params = F.conv1d(xs, self.x_proj_weight.view(-1, dim, 1), groups=4)
        dt, B, C = params.view(batch, 4, -1, length).split(
            [self.dt_rank, self.d_state, self.d_state], dim=2)
        dt = F.conv1d(dt.reshape(batch, -1, length),
                      self.dt_projs_weight.view(4 * dim, -1, 1), groups=4)
        ys = selective_scan(
            xs, dt.contiguous(), -self.A_logs.float().exp(),
            B.contiguous(), C.contiguous(), self.Ds.float(),
            self.dt_projs_bias.flatten().float())
        y = cross_merge(ys.view(batch, 4, dim, length), h, w)
        return self.out_proj(self.out_norm(y).to(x.dtype))
