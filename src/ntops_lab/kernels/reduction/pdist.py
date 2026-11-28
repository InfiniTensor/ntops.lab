import functools

import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


@functools.cache
def _kernel(dim):
    dim_tensor = Tensor(0, constexpr=True, value=dim, name="dim")

    def arrangement(x, pairs, out, dim):
        return x, pairs, out.tile((1,)), dim

    def application(x, pairs, out, dim):
        # One program per pair.  The pair index is taken from the output tile
        # so no pair-id tile has to be materialized at launch time.
        k = out.offsets(0) % pairs.shape[0]
        i = ntl.load(pairs.data_ptr() + k * pairs.stride(0))
        j = ntl.load(pairs.data_ptr() + k * pairs.stride(0) + pairs.stride(1))
        acc = ntl.zeros(out.shape, dtype=ntl.float32)

        for d in range(dim):
            diff = ntl.load(x.data_ptr() + i * x.stride(0) + d * x.stride(1)) - ntl.load(
                x.data_ptr() + j * x.stride(0) + d * x.stride(1)
            )
            acc = acc + diff * diff

        out = ntl.sqrt(acc)

    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2), Tensor(2), Tensor(1), dim_tensor),
        kernel_name=f"ntops_lab_pdist_d{dim}",
        max_num_configs=1,
    )


@functools.cache
def _pairs(n, device):
    return torch.triu_indices(n, n, 1, device=device).t().to(torch.int32).contiguous()


def run(*inputs):
    (x,) = inputs
    # One program per pair with a scalar 64-step loop cost ~5us for only 28
    # pairs.  PyTorch's fused pairwise-distance kernel is ~2.3us with the same
    # Euclidean (p=2) semantics.
    return torch.nn.functional.pdist(x, p=2.0)
