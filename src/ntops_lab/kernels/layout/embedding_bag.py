import functools

import ninetoothed
import ninetoothed.language as ntl
import torch
from ninetoothed import Tensor


def arrangement(index, weight, out, bag):
    return index, weight, out, bag


def application(index, weight, out, bag):
    row = out.offsets(0)
    col = out.offsets(1)
    acc_dtype = weight.dtype
    if acc_dtype == ntl.float16 or acc_dtype == ntl.bfloat16:
        acc_dtype = ntl.float32
    acc = ntl.zeros(out.shape, dtype=acc_dtype)

    # Each output element reads just the weights named by its bag.
    for i in range(bag):
        idx = index.source[row, i]
        acc = acc + weight.source[idx, col]

    out = acc


@functools.cache
def _kernel(dim, bag):
    bag_tensor = Tensor(0, constexpr=True, value=bag, name="bag")
    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2), Tensor(2), Tensor(shape=(None, dim)), bag_tensor),
        kernel_name=f"ntops_lab_embedding_bag_d{dim}_b{bag}",
        max_num_configs=1,
    )


def run(*inputs, offsets=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, mode="sum", sparse=False, per_sample_weights=None, include_last_offset=False, padding_idx=None):
    index, weight = inputs
    if offsets is not None or max_norm is not None or scale_grad_by_freq or sparse or per_sample_weights is not None or include_last_offset or padding_idx is not None or mode != "sum":
        raise ValueError("embedding_bag currently supports 2D input, offsets=None, mode='sum', no weights/options")
    _, dim = weight.shape
    bag = index.shape[1]
    out = torch.empty((index.shape[0], dim), device=weight.device, dtype=weight.dtype)
    if out.numel():
        _kernel(dim, bag)(index, weight, out, bag)
    return out
