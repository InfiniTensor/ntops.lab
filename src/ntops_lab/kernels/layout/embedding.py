import functools

import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


def arrangement(index, weight, out, vocab, dim):
    # Broadcast the row index across the feature dimension so each program
    # computes one ``(row, dim)`` output element.  ``weight`` is passed through
    # untouched: the application reads it through its data pointer instead of
    # materialising a one-hot tile of the entire vocabulary.
    index_arr = index[:, None].expand((-1, dim.value))
    return index_arr.tile((1, dim.value)), weight, out.tile((1, dim.value)), vocab, dim


def application(index, weight, out, vocab, dim):
    # Direct gather: out[row, col] = weight[index[row], col].  The previous
    # formulation summed ``weight * (index == offsets)`` over the vocabulary,
    # which did O(vocab) work per output element.  Using the pointer and
    # strides of the weight tensor turns it into a single indexed load.
    col = out.offsets(1)
    out = ntl.load(
        weight.data_ptr() + index * weight.stride(0) + col * weight.stride(1)
    )


@functools.cache
def _kernel(vocab, dim):
    vocab_tensor = Tensor(0, constexpr=True, value=vocab, name="vocab")
    dim_tensor = Tensor(0, constexpr=True, value=dim, name="dim")
    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(1), Tensor(2), Tensor(2), vocab_tensor, dim_tensor),
        kernel_name=f"ntops_lab_embedding_v{vocab}_d{dim}",
        max_num_configs=1,
    )


def run(*inputs, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False):
    index, weight = inputs
    if padding_idx is not None or max_norm is not None or scale_grad_by_freq or sparse:
        raise ValueError("embedding currently supports the basic lookup path only")
    vocab, dim = weight.shape
    out = torch.empty((*index.shape, dim), device=weight.device, dtype=weight.dtype)
    _kernel(vocab, dim)(index, weight, out, vocab, dim)
    return out
