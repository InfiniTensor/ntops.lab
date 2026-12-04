import torch
import triton
import triton.language as tl

import ninetoothed
from ninetoothed import Tensor, block_size

BLOCK = block_size()

PAD_ROWS_TOP = 2
PAD_ROWS_BOTTOM = 1


@triton.jit
def _lean_pad2d_rows_kernel(x, out, n_elem, in_h, in_w, out_w, top: tl.constexpr, BLOCK: tl.constexpr):
    """Row-only constant padding in one pass (no memset + copy pair)."""
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elem
    r = off // out_w - top
    c = off % out_w
    inside = (r >= 0) & (r < in_h)
    value = tl.load(x + (r * in_w + c), mask=mask & inside, other=0.0)
    tl.store(out + off, value, mask=mask)


def arrangement(x, out):
    x_arr, out_arr = x[:, :].flatten(), out[2:-1, :].flatten()
    return x_arr.tile((BLOCK,)), out_arr.tile((BLOCK,))


def application(x, out):
    out = x


kernel = ninetoothed.make(arrangement, application, (Tensor(2), Tensor(2)), kernel_name="ntops_lab_pad2d_rows")


def run(*inputs):
    x, = inputs
    out = torch.empty(
        (x.shape[0] + PAD_ROWS_TOP + PAD_ROWS_BOTTOM, x.shape[1]), device=x.device, dtype=x.dtype
    )
    n_elem = out.numel()
    _lean_pad2d_rows_kernel[(triton.cdiv(n_elem, 1024),)](
        x, out, n_elem, x.shape[0], x.shape[1], out.shape[1], PAD_ROWS_TOP, BLOCK=1024
    )
    return out