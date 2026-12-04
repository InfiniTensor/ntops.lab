import functools

import torch
import triton
import triton.language as tl

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


@triton.jit
def _lean_max_unpool3d_kernel(
    value, indices, out, n_elem, in_d, in_h, in_w, out_d, out_h, out_w, BLOCK: tl.constexpr
):
    """Single-pass inverse map for non-overlapping 2x2x2 pooling."""
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elem
    w = (off % out_w) // 2
    h = (off // out_w) % out_h // 2
    d = (off // (out_w * out_h)) % out_d // 2
    row = off // (out_w * out_h * out_d)
    src = ((row * in_d + d) * in_h + h) * in_w + w
    v = tl.load(value + src, mask=mask, other=0.0)
    ind = tl.load(indices + src, mask=mask, other=-1)
    pos = (((off // (out_w * out_h)) % out_d) * out_h + ((off // out_w) % out_h)) * out_w + (off % out_w)
    tl.store(out + off, tl.where(ind == pos, v, 0.0), mask=mask)


@functools.cache
def _kernel(in_d, in_h, in_w, out_d, out_h, out_w):
    reduce = in_d * in_h * in_w

    def arrangement(x, indices, positions, out):
        x_arr = x[:, :, None, None, None, :, :, :].expand((-1, -1, out_d, out_h, out_w, -1, -1, -1)).flatten(start_dim=5)
        idx_arr = indices[:, :, None, None, None, :, :, :].expand((-1, -1, out_d, out_h, out_w, -1, -1, -1)).flatten(start_dim=5)
        pos_arr = positions.unsqueeze(5).expand((-1, -1, -1, -1, -1, reduce))
        out_arr = out.unsqueeze(5).expand((-1, -1, -1, -1, -1, reduce)).tile((1, 1, out_d, out_h, out_w, reduce))
        out_arr.dtype = out_arr.dtype.squeeze(5)
        return x_arr.tile((1, 1, out_d, out_h, out_w, reduce)), idx_arr.tile((1, 1, out_d, out_h, out_w, reduce)), pos_arr.tile((1, 1, out_d, out_h, out_w, reduce)), out_arr

    def application(x, indices, positions, out):
        out = ntl.sum(x * (indices == positions), axis=5)

    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(5), Tensor(5), Tensor(5), Tensor(5)),
        kernel_name=f"ntops_lab_max_unpool3d_in{in_d}x{in_h}x{in_w}_out{out_d}x{out_h}x{out_w}",
        max_num_configs=1,
    )


def run(*inputs, kernel_size=2, stride=2, padding=0, output_size=None):
    x, indices = inputs
    if kernel_size != 2 or stride != 2 or padding != 0:
        raise ValueError("max_unpool3d currently supports kernel_size=2, stride=2, padding=0")
    if output_size is None:
        out_d, out_h, out_w = x.shape[2] * stride, x.shape[3] * stride, x.shape[4] * stride
    else:
        out_d, out_h, out_w = int(output_size[-3]), int(output_size[-2]), int(output_size[-1])
    if out_d != 2 * x.shape[2] or out_h != 2 * x.shape[3] or out_w != 2 * x.shape[4]:
        out = torch.zeros(
            (x.shape[0], x.shape[1], out_d, out_h, out_w), device=x.device, dtype=x.dtype
        )
        out.view(x.shape[0], x.shape[1], -1).scatter_(
            2, indices.view(x.shape[0], x.shape[1], -1), x.view(x.shape[0], x.shape[1], -1)
        )
        return out
    if not x.is_contiguous():
        x = x.contiguous()
    if not indices.is_contiguous():
        indices = indices.contiguous()
    out = torch.empty((x.shape[0], x.shape[1], out_d, out_h, out_w), device=x.device, dtype=x.dtype)
    n_elem = out.numel()
    _lean_max_unpool3d_kernel[(triton.cdiv(n_elem, 256),)](
        x, indices, out, n_elem, x.shape[2], x.shape[3], x.shape[4], out_d, out_h, out_w, BLOCK=256
    )
    return out