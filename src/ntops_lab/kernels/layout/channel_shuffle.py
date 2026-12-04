import torch
import triton
import triton.language as tl
import ninetoothed
from ninetoothed import Tensor, block_size

BLOCK = block_size()

GROUPS = 4

# Lean, minimal-index launcher: for each output element compute the source
# channel directly (oc -> g, cpg -> g*CpG + cpg).  This avoids the 5-D
# tile/ravel/squeeze decomposition that the DSL arrangement emits (223 divs),
# and stays fully coalesced inside each H*W-contiguous channel row.
_LEAN_BLOCK = 512
_LEAN_WARPS = 1


@triton.jit
def _lean_channel_shuffle_kernel(
    x,
    out,
    n_elem,
    channels,
    inner,
    groups,
    channels_per_group,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elem
    oc = (off // inner) % channels
    n = off // (channels * inner)
    w = off % inner
    g = oc % groups
    cpg = oc // groups
    src = (n * channels + g * channels_per_group + cpg) * inner + w
    tl.store(out + off, tl.load(x + src, mask=mask), mask=mask)


def arrangement(x, out):
    channels_per_group = x.shape[1] // GROUPS
    x_arr = x.tile((1, channels_per_group, 1, 1)).ravel().squeeze((4, 6, 7))
    x_arr = x_arr.permute((0, 4, 1, 2, 3))
    x_arr = x_arr.flatten(start_dim=1, end_dim=3)
    return x_arr.flatten().tile((BLOCK,)), out.flatten().tile((BLOCK,))


def application(x, out):
    out = x


# Kept for tooling (dump_kernel); run() uses the lean kernel below.
kernel = ninetoothed.make(arrangement, application, (Tensor(4), Tensor(4)), kernel_name="ntops_lab_channel_shuffle")


def run(*inputs, groups=GROUPS):
    (x,) = inputs
    if groups != GROUPS:
        raise ValueError("channel_shuffle currently supports groups=4")
    if x.shape[1] % groups != 0:
        raise ValueError("channels must be divisible by groups")
    if not x.is_contiguous():
        x = x.contiguous()
    out = torch.empty_like(x)
    channels = x.shape[1]
    inner = 1
    for dim in x.shape[2:]:
        inner *= dim
    n_elem = x.numel()
    grid = (triton.cdiv(n_elem, _LEAN_BLOCK),)
    _lean_channel_shuffle_kernel[grid](
        x, out, n_elem, channels, inner, groups, channels // groups,
        BLOCK=_LEAN_BLOCK, num_warps=_LEAN_WARPS,
    )
    return out