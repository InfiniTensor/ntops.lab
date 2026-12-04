import functools

import torch
import triton
import triton.language as tl

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


@triton.jit
def _lean_max_unpool1d_kernel(value, indices, out, n_elem, in_l, out_l, BLOCK: tl.constexpr):
    """Single-pass inverse map for non-overlapping 2x pooling.

    For an output position ``w`` the only input element that can scatter here
    is the one of its own window, ``window = w // 2``.  Loading that input
    value and its pooling index lets one kernel write the whole output
    (zeros included), instead of a memset followed by a scatter.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elem
    w = off % out_l
    src = (off // out_l) * in_l + (w // 2)
    v = tl.load(value + src, mask=mask, other=0.0)
    ind = tl.load(indices + src, mask=mask, other=-1)
    tl.store(out + off, tl.where(ind == w, v, 0.0), mask=mask)


@functools.cache
def _kernel(in_l, out_l):
    def arrangement(x, indices, positions, out):
        x_arr = x[:, :, None, :].expand((-1, -1, out_l, -1))
        idx_arr = indices[:, :, None, :].expand((-1, -1, out_l, -1))
        pos_arr = positions.unsqueeze(3).expand((-1, -1, -1, in_l))
        out_arr = out.unsqueeze(3).expand((-1, -1, -1, in_l)).tile((1, 1, out_l, in_l))
        out_arr.dtype = out_arr.dtype.squeeze(3)
        return x_arr.tile((1, 1, out_l, in_l)), idx_arr.tile((1, 1, out_l, in_l)), pos_arr.tile((1, 1, out_l, in_l)), out_arr

    def application(x, indices, positions, out):
        out = ntl.sum(x * (indices == positions), axis=3)

    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(3), Tensor(3), Tensor(3), Tensor(3)),
        kernel_name=f"ntops_lab_max_unpool1d_in{in_l}_out{out_l}",
        max_num_configs=1,
    )


def run(*inputs, kernel_size=2, stride=2, padding=0, output_size=None):
    x, indices = inputs
    if kernel_size != 2 or stride != 2 or padding != 0:
        raise ValueError("max_unpool1d currently supports kernel_size=2, stride=2, padding=0")
    out_l = int(output_size[-1]) if output_size is not None else x.shape[2] * stride
    if out_l != 2 * x.shape[2]:
        out = torch.zeros((x.shape[0], x.shape[1], out_l), device=x.device, dtype=x.dtype)
        out.scatter_(2, indices, x)
        return out
    if not x.is_contiguous():
        x = x.contiguous()
    if not indices.is_contiguous():
        indices = indices.contiguous()
    out = torch.empty((x.shape[0], x.shape[1], out_l), device=x.device, dtype=x.dtype)
    n_elem = out.numel()
    _lean_max_unpool1d_kernel[(triton.cdiv(n_elem, 256),)](
        x, indices, out, n_elem, x.shape[2], out_l, BLOCK=256
    )
    return out