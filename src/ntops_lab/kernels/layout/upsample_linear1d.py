import torch
import triton
import triton.language as tl

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

from ._upsample_common import normalize_scale_factor

TILE_WIDTH = 16


@triton.jit
def _lean_upsample_linear1d_scale2_kernel(x, out, n_elem, n_in, n_out, BLOCK: tl.constexpr):
    """Linear interpolation with ``align_corners=False`` and ``scale_factor=2``.

    For output index ``o`` the source coordinate is ``o / 2 - 0.25``, so even
    outputs are ``0.25 * x[i - 1] + 0.75 * x[i]`` and odd outputs are
    ``0.75 * x[i] + 0.25 * x[i + 1]`` with ``i = o // 2``.  Clamping ``i - 1``
    and ``i + 1`` to the valid range reproduces the edge padding of the
    reference implementation.  Computing the indices arithmetically removes the
    strided 16-wide tiling loop of the DSL version.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elem
    i = off % n_out // 2
    base = off // n_out * n_in
    cur = tl.load(x + base + i, mask=mask, other=0.0).to(tl.float32)
    prev = tl.load(x + base + tl.maximum(i - 1, 0), mask=mask, other=0.0).to(tl.float32)
    nxt = tl.load(x + base + tl.minimum(i + 1, n_in - 1), mask=mask, other=0.0).to(tl.float32)
    even = off % 2 == 0
    low = tl.where(i == 0, cur, prev * 0.25 + cur * 0.75)
    high = tl.where(i == n_in - 1, cur, cur * 0.75 + nxt * 0.25)
    tl.store(out + off, tl.where(even, low, high), mask=mask)


def arrangement(x, out):
    xw = x.pad(((0, 0), (0, 0), (1, 1)))
    xw = xw.tile((1, 1, TILE_WIDTH + 2), strides=(-1, -1, TILE_WIDTH), floor_mode=True)
    xw = xw.ravel()
    xw = xw.flatten(end_dim=3).flatten(start_dim=1)
    xw = xw.tile((1, -1))
    xw.dtype = xw.dtype.squeeze(0)

    ow = out.tile((1, 1, TILE_WIDTH * 2), strides=(-1, -1, TILE_WIDTH * 2), floor_mode=True)
    ow = ow.ravel()
    ow = ow.flatten(end_dim=3).flatten(start_dim=1)
    ow = ow.tile((1, -1))
    ow.dtype = ow.dtype.squeeze(0)
    return xw, ow


def application(x, out):
    for i in range(16):
        prev = x[i].to(ntl.float32)
        cur = x[i + 1].to(ntl.float32)
        nxt = x[i + 2].to(ntl.float32)
        valid = x[i + 1].offsets(-1) < x.source.shape[-1]
        first = x[i + 1].offsets(-1) == 0
        last = x[i + 1].offsets(-1) == x.source.shape[-1] - 1
        even = ntl.where(first, cur, prev * 0.25 + cur * 0.75)
        odd = ntl.where(last, cur, cur * 0.75 + nxt * 0.25)
        out[2 * i] = ntl.where(valid, even, out[2 * i].to(ntl.float32))
        out[2 * i + 1] = ntl.where(valid, odd, out[2 * i + 1].to(ntl.float32))


kernel = ninetoothed.make(
    arrangement,
    application,
    (Tensor(3, other=0.0), Tensor(3)),
    kernel_name="ntops_lab_upsample_linear1d_scale2_align_false",
    max_num_configs=1,
)


def run(*inputs, scale_factor=2):
    (x,) = inputs
    (scale,) = normalize_scale_factor(scale_factor, 1)
    if scale != 2:
        raise NotImplementedError("upsample_linear1d currently supports scale_factor=2")
    if not x.is_contiguous():
        x = x.contiguous()
    n_in = x.shape[2]
    n_out = n_in * scale
    out = torch.empty((x.shape[0], x.shape[1], n_out), device=x.device, dtype=x.dtype)
    n_elem = out.numel()
    _lean_upsample_linear1d_scale2_kernel[(triton.cdiv(n_elem, 1024),)](
        x, out, n_elem, n_in, n_out, BLOCK=1024
    )
    return out