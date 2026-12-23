"""Four independent selective scans used by VMamba's v05_noz path.

Adapted from VMamba (MIT, see licenses/VMamba.txt). The PyTorch path is
also the reference implementation for validation on machines without CUDA.
"""

import warnings
from functools import lru_cache

import torch
from torch.nn import functional as F


def cross_scan(x):
    """NCHW -> (batch, row/column/reverse row/reverse column, C, H*W)."""
    pair = torch.stack((x.flatten(2), x.transpose(2, 3).flatten(2)), dim=1)
    return torch.cat((pair, pair.flip(-1)), dim=1)


def cross_merge(ys, height, width):
    pair = ys[:, :2] + ys[:, 2:].flip(-1)
    rows = pair[:, 0].unflatten(-1, (height, width))
    columns = pair[:, 1].unflatten(-1, (width, height)).transpose(2, 3)
    return rows + columns


def selective_scan_torch(u, delta, A, B, C, D, delta_bias):
    """Grouped real-valued SSM recurrence with a softplus time step.

    u and delta have shape (batch, groups*channels, length), B and C
    have shape (batch, groups, state, length). Carry state between chunks
    to limit intermediate storage during inference on large patches.
    """
    batch, groups, n, length = B.shape
    u = u.float().reshape(batch, groups, -1, length)
    dt = F.softplus(delta.float() + delta_bias.float()[:, None]).view_as(u)
    A = A.float().view(groups, -1, n)
    state = u.new_zeros((*u.shape[:3], n))
    outputs = []
    for start in range(0, length, 256):
        part = slice(start, start + 256)
        step = dt[..., part, None]
        decay = torch.exp(step * A[:, :, None, :])
        drive = step * B[..., part].float().transpose(-1, -2).unsqueeze(2) * u[..., part, None]
        readout = C[..., part].float().transpose(-1, -2).unsqueeze(2)
        states = []
        for a, b in zip(decay.unbind(3), drive.unbind(3)):
            state = a * state + b
            states.append(state)
        outputs.append((torch.stack(states, dim=3) * readout).sum(-1))
    return torch.cat(outputs, -1).flatten(1, 2) + u.flatten(1, 2) * D.float()[:, None]


@lru_cache(maxsize=1)
def _cuda_backend():
    try:
        import selective_scan_cuda_oflex
        return "oflex", selective_scan_cuda_oflex
    except ImportError:
        try:
            import selective_scan_cuda
            return "mamba", selective_scan_cuda
        except ImportError:
            warnings.warn("No CUDA selective scan extension found. "
                          "The PyTorch reference scan is slow on large images.")
            return None, None


class _SelectiveScanCUDA(torch.autograd.Function):
    """Original csms6s.py calling conventions, specialized to this backbone."""

    @staticmethod
    def forward(ctx, u, dt, A, B, C, D, bias):
        name, op = _cuda_backend()
        if name == "oflex":
            out, state, *_ = op.fwd(u, dt, A, B, C, D, bias, True, 1, True)
        else:
            out, state, *_ = op.fwd(u, dt, A, B, C, D, None, bias, True)
        ctx.save_for_backward(u, dt, A, B, C, D, bias, state)
        return out

    @staticmethod
    def backward(ctx, grad):
        u, dt, A, B, C, D, bias, state = ctx.saved_tensors
        name, op = _cuda_backend()
        grad = grad.contiguous()
        if name == "oflex":
            grads = op.bwd(u, dt, A, B, C, D, bias, grad, state, True, 1)
        else:
            grads = op.bwd(u, dt, A, B, C, D, None, bias, grad, state, None, None, True, False)
        return tuple(grads[:7])


def selective_scan(u, dt, A, B, C, D, bias):
    if u.is_cuda and _cuda_backend()[0] is not None:
        return _SelectiveScanCUDA.apply(u, dt, A, B, C, D, bias)
    return selective_scan_torch(u, dt, A, B, C, D, bias)
