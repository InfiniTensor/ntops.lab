import functools

import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size


# The previous implementation lowered adaptive_avg_pool3d into
# out_d * 2 separate 2D average-pool kernels with Python-side accumulation
# and a torch.cat (~12.5us).  A single 3D pooling kernel folds (kd,kh,kw)
# into a reduction over the flattened windows.
@functools.cache
def _make_kernel(kd, kh, kw, denom):
    block = block_size()

    def arrangement(x, out, denom_tensor):
        xa = x.tile((1, 1, kd, kh, kw), strides=(-1, -1, kd, kh, kw), floor_mode=True)
        xa = xa.ravel().flatten(end_dim=5).flatten(start_dim=1)
        xa = xa.tile((block, -1))

        oa = out.ravel().flatten()
        oa = oa.tile((block,))
        oa.dtype = oa.dtype.squeeze(1)
        return xa, oa, denom_tensor

    def application(x, out, denom_tensor):
        out = ntl.sum(x, axis=1) / denom_tensor

    return ninetoothed.make(
        arrangement,
        application,
        (
            Tensor(5),
            Tensor(5),
            Tensor(0, constexpr=True, value=denom, name="denom"),
        ),
        kernel_name=f"ntops_lab_adaptive_avg_pool3d_fused_{kd}_{kh}_{kw}",
        max_num_configs=1,
    )


def run(*inputs, output_size=None):
    (x,) = inputs
    if output_size is None:
        output_size = (2, 8, 8)
    od, oh, ow = (int(v) for v in output_size)
    kd, kh, kw = x.shape[2] // od, x.shape[3] // oh, x.shape[4] // ow
    out = torch.empty(
        (x.shape[0], x.shape[1], od, oh, ow), device=x.device, dtype=x.dtype
    )
    _make_kernel(kd, kh, kw, kd * kh * kw)(x, out, kd * kh * kw)
    return out


def _legacy_run(*inputs):
    """Previous per-slice implementation, kept for reference."""
    from ntops_lab.kernels.layout.avg_pool2d import _pool2d

    (x,) = inputs
    values = []
    for d in range(0, x.shape[2], 2):
        cur = None
        for kd in range(2):
            part = _pool2d(
                x[:, :, d + kd, :, :],
                "avg",
                kernel_size=(4, 4),
                stride=(4, 4),
                padding=(0, 0),
            )
            cur = part if cur is None else cur + part
        values.append((cur / 2.0)[:, :, None, :, :])
    return torch.cat(values, dim=2)
