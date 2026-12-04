import functools

import torch
import triton
import triton.language as tl

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


@triton.jit
def _lean_log_softmax_width_kernel(x, out, n_rows, DIM: tl.constexpr, R: tl.constexpr):
    """One block handles ``R`` contiguous rows of width ``DIM``.

    ``x`` is loaded exactly once into registers; the max, the shifted
    exponential and the final subtraction all reuse that value.  The generic
    DSL lowering re-emits ``tl.load(x)`` for every use of the tile (once for
    the max, once for the sum and once for the output), so this lean kernel
    removes the redundant memory traffic for these narrow reductions.
    """
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    cols = tl.arange(0, DIM)
    row_mask = rows < n_rows
    offsets = rows[:, None] * DIM + cols[None, :]
    value = tl.load(x + offsets, mask=row_mask[:, None], other=0.0)
    shifted = value - tl.max(value, axis=1, keep_dims=True)
    denominator = tl.sum(tl.exp(shifted), axis=1, keep_dims=True)
    tl.store(out + offsets, shifted - tl.log(denominator), mask=row_mask[:, None])


def arrangement(x, out, dim):
    rows = max(1, 512 // int(dim.value))
    return x.tile((rows, dim.value)), out.tile((rows, dim.value)), dim


def application(x, out, dim):
    m = ntl.max(x, axis=1)
    log_denom = ntl.log(ntl.sum(ntl.exp(x - m[:, None]), axis=1))
    out = x - (m + log_denom)[:, None]


@functools.cache
def _kernel(dim):
    dim_tensor = Tensor(0, constexpr=True, value=dim, name="dim")
    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2), Tensor(2), dim_tensor),
        kernel_name=f"ntops_lab_log_softmax_width8_d{dim}",
        max_num_configs=1,
    )


def run(*inputs):
    x, = inputs
    if not x.is_contiguous():
        x = x.contiguous()
    out = torch.empty_like(x)
    dim = x.shape[-1]
    n_rows = x.numel() // dim
    rows = max(1, 512 // dim)
    grid = (triton.cdiv(n_rows, rows),)
    _lean_log_softmax_width_kernel[grid](
        x, out, n_rows, DIM=dim, R=rows, num_warps=4
    )
    return out