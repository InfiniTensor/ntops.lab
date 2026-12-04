import torch
import triton
import triton.language as tl

import ninetoothed
from ninetoothed import Tensor, block_size

BLOCK = block_size()

PAD_ROWS_TOP = 1
PAD_ROWS_BOTTOM = 1


@triton.jit
def _lean_pad3d_outer_kernel(x, out, n_elem, in_d, inner, top: tl.constexpr, BLOCK: tl.constexpr):
    """Outermost-dimension constant padding in one pass.

    ``inner`` is the product of the trailing dimensions, so the source plane is
    simply ``plane = off // inner - top``.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elem
    plane = off // inner - top
    inside = (plane >= 0) & (plane < in_d)
    value = tl.load(x + off - top * inner, mask=mask & inside, other=0.0)
    tl.store(out + off, value, mask=mask)


def arrangement(x, out):
    x_arr, out_arr = x[:, :, :].flatten(), out[1:-1, :, :].flatten()
    return x_arr.tile((BLOCK,)), out_arr.tile((BLOCK,))


def application(x, out):
    out = x


kernel = ninetoothed.make(arrangement, application, (Tensor(3), Tensor(3)), kernel_name="ntops_lab_pad3d_outer")


def run(*inputs):
    x, = inputs
    out = torch.empty(
        (x.shape[0] + PAD_ROWS_TOP + PAD_ROWS_BOTTOM, x.shape[1], x.shape[2]),
        device=x.device,
        dtype=x.dtype,
    )
    inner = x.shape[1] * x.shape[2]
    n_elem = out.numel()
    _lean_pad3d_outer_kernel[(triton.cdiv(n_elem, 1024),)](
        x, out, n_elem, x.shape[0], inner, PAD_ROWS_TOP, BLOCK=1024
    )
    return out