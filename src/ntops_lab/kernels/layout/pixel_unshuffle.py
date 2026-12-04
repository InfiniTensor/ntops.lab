import torch
import triton
import triton.language as tl

import ninetoothed
from ninetoothed import Tensor, block_size

BLOCK = block_size()

DOWNSCALE = 2


@triton.jit
def _lean_pixel_unshuffle_kernel(
    x, out, n_elem, channels, in_h, in_w, out_h, out_w, BLOCK: tl.constexpr
):
    """Gather each output element from its (n, c, block, position) source.

    The DSL arrangement goes through a 6-D tile/permute chain whose flat index
    produces a heavy div/mod sequence; computing the source offset directly
    keeps the kernel fully coalesced on the output and close to the copy
    bandwidth limit.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elem
    wo = off % out_w
    ho = (off // out_w) % out_h
    out_channel = (off // (out_w * out_h)) % (channels * 4)
    n = off // (out_w * out_h * channels * 4)
    c = out_channel // 4
    block = out_channel % 4
    dh = block // 2
    dw = block % 2
    src = ((n * channels + c) * in_h + ho * 2 + dh) * in_w + wo * 2 + dw
    tl.store(out + off, tl.load(x + src, mask=mask), mask=mask)


def arrangement(x, out):
    x_arr = x.tile((1, 1, DOWNSCALE, DOWNSCALE)).ravel().squeeze((4, 5))
    x_arr = x_arr.permute((0, 1, 4, 5, 2, 3))
    x_arr = x_arr.flatten(start_dim=1, end_dim=4)
    return x_arr.flatten().tile((BLOCK,)), out.flatten().tile((BLOCK,))


def application(x, out):
    out = x


kernel = ninetoothed.make(arrangement, application, (Tensor(4), Tensor(4)), kernel_name="ntops_lab_pixel_unshuffle")


def run(*inputs, downscale_factor=DOWNSCALE):
    (x,) = inputs
    if downscale_factor != DOWNSCALE:
        raise ValueError("pixel_unshuffle currently supports downscale_factor=2")
    if not x.is_contiguous():
        x = x.contiguous()
    n, c, h, w = x.shape
    out_h, out_w = h // DOWNSCALE, w // DOWNSCALE
    out = torch.empty((n, c * DOWNSCALE * DOWNSCALE, out_h, out_w), device=x.device, dtype=x.dtype)
    n_elem = out.numel()
    _lean_pixel_unshuffle_kernel[(triton.cdiv(n_elem, 1024),)](
        x, out, n_elem, c, h, w, out_h, out_w, BLOCK=1024
    )
    return out