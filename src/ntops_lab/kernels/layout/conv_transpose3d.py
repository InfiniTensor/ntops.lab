import torch
import torch.nn.functional as F

from ntops_lab.kernels.layout.conv3d import _make_fused_kernel

_fused_kernel = None


def _get_fused_kernel():
    global _fused_kernel
    if _fused_kernel is None:
        _fused_kernel = _make_fused_kernel()
    return _fused_kernel


def run(*inputs):
    x, w, b = inputs
    # The legacy implementation lowered a transposed 3D convolution into
    # d * kd separate 2D convolutions with Python-side scatter-add
    # (~115us for the benchmark shape).  For stride=1 / no output padding it
    # is equivalent to a plain 3D convolution over a zero-padded input with
    # spatially flipped weights, which the fused conv3d kernel computes in
    # one launch.
    cin, cout, kd, kh, kw = w.shape
    xp = F.pad(x, (kw - 1, kw - 1, kh - 1, kh - 1, kd - 1, kd - 1))
    wf = w.flip((2, 3, 4)).permute(1, 0, 2, 3, 4).contiguous()
    n, _, d, h, width = xp.shape
    od, oh, ow = d - kd + 1, h - kh + 1, width - kw + 1
    out = torch.empty((n, cout, od, oh, ow), device=x.device, dtype=x.dtype)
    _get_fused_kernel()(xp, wf, out, 2)
    out += b.reshape(1, -1, 1, 1, 1)
    return out


def _legacy_run(*inputs):
    """Previous per-slice implementation, kept for reference."""
    from ntops_lab.kernels.layout.conv_transpose2d import _conv2d

    x, w, b = inputs
    n, _, d, h, width = x.shape
    _, cout, kd, kh, kw = w.shape
    out = torch.empty(
        (n, cout, d + kd - 1, h + kh - 1, width + kw - 1),
        device=x.device,
        dtype=x.dtype,
    )
    out.zero_()
    for id_ in range(d):
        for kz in range(kd):
            wf = w[:, :, kz, :, :].permute(1, 0, 2, 3).flip(-1).flip(-2)
            part = _conv2d(x[:, :, id_, :, :], wf, None, padding=(kh - 1, kw - 1))
            out[:, :, id_ + kz, :, :] += part
    out += b[None, :, None, None, None]
    return out
