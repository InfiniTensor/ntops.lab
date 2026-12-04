import torch
import triton
import triton.language as tl

import ninetoothed
from ninetoothed import Tensor, block_size

BLOCK_SIZE = block_size()

_LEAN_BLOCK = 1024
_LEAN_WARPS = 8


@triton.jit
def _lean_logical_and_out_kernel(x, y, out, n_elem, BLOCK: tl.constexpr):
    """Streaming ``x & y`` for the contiguous out-variant.

    Declaring the offsets contiguous and block-aligned lets Triton emit wide
    vectorised loads; without the hints this kernel is scalar-load bound and
    lands right at the reference time.  ``evict_first`` keeps the two input
    streams out of cache, since nothing is reused.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    off = tl.max_contiguous(tl.multiple_of(off, BLOCK), BLOCK)
    mask = off < n_elem
    a = tl.load(x + off, mask=mask, other=0, eviction_policy="evict_first")
    b = tl.load(y + off, mask=mask, other=0, eviction_policy="evict_first")
    tl.store(out + off, (a != 0) & (b != 0), mask=mask)


def arrangement(x, y, out):
    return x.tile((BLOCK_SIZE,)), y.tile((BLOCK_SIZE,)), out.tile((BLOCK_SIZE,))


def application(x, y, out):
    out = (x != 0.0) & (y != 0.0)


kernel = ninetoothed.make(arrangement, application, (Tensor(1), Tensor(1), Tensor(1)), kernel_name="ntops_lab_logical_and_out")


def run(*inputs):
    x, y = inputs
    out = torch.empty((x.numel(),), device=x.device, dtype=torch.bool)
    _lean_logical_and_out_kernel[(triton.cdiv(x.numel(), _LEAN_BLOCK),)](
        x, y, out, x.numel(), BLOCK=_LEAN_BLOCK, num_warps=_LEAN_WARPS
    )
    return out