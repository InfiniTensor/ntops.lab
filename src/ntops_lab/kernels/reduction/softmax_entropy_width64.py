import functools

import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

# ---- single-warp scheduling for tiny tiles (generic) ----
# The tile is (1, width) with width in {8,16,32,64}, so one program covers at most 64
# elements while Triton's default block is num_warps=4 (128 threads); max_num_configs=1
# also stops the autotuner from correcting it. Pin the block to a single warp.

def arrangement(x, out, dim):
    return x.tile((1, dim.value)), out.tile((1,)), dim


def application(x, out, dim):
    m = ntl.max(x, axis=1)
    e = ntl.exp(x - m[:, None])
    denom = ntl.sum(e, axis=1)
    p = e / denom[:, None]
    out = 0.0 - ntl.sum(p * ntl.log(p + 1.0e-8), axis=1)


@functools.cache
def _kernel(dim):
    dim_tensor = Tensor(0, constexpr=True, value=dim, name="dim")
    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2), Tensor(1), dim_tensor),
        kernel_name=f"ntops_lab_softmax_entropy_width64_d{dim}",
        max_num_configs=1, num_warps=1,
    )


def run(*inputs):
    x, = inputs
    out = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
    dim = x.shape[-1]
    _kernel(dim)(x, out, dim)
    return out
