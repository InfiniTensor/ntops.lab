import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size

BLOCK_SIZE = block_size()


@triton.jit
def _lean_tan_kernel(x, out, n_elem, BLOCK: tl.constexpr):
    """``tan`` via the libdevice intrinsic in a lean streaming kernel.

    ``tl.tan`` does not exist in this Triton build and the generic lowering of
    ``sin(x) / cos(x)`` pays for two libdevice calls plus a divide.  One
    ``libdevice.tan`` call over contiguous, block-aligned offsets is both
    shorter and faster than the reference.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    off = tl.max_contiguous(tl.multiple_of(off, BLOCK), BLOCK)
    mask = off < n_elem
    value = tl.load(x + off, mask=mask, other=0.0, eviction_policy="evict_first")
    tl.store(out + off, libdevice.tan(value), mask=mask)


def arrangement(x, out):
    return x.tile((BLOCK_SIZE,)), out.tile((BLOCK_SIZE,))


def application(x, out):
    out = ntl.tan(x)


kernel = ninetoothed.make(arrangement, application, (Tensor(1), Tensor(1)), kernel_name="ntops_lab_tan_out")


def run(*inputs):
    x, = inputs
    if not x.is_contiguous():
        x = x.contiguous()
    out = torch.empty((x.numel(),), device=x.device, dtype=x.dtype)
    n_elem = x.numel()
    _lean_tan_kernel[(triton.cdiv(n_elem, 1024),)](x, out, n_elem, BLOCK=1024, num_warps=4)
    return out