import torch
import ninetoothed
from ninetoothed import Tensor, block_size

BLOCK = block_size()
NDIM = 4

def arrangement(x, out):
    return x.flatten().tile((BLOCK,)), out.flatten().tile((BLOCK,))

def application(x, out):
    out = x

kernel = ninetoothed.make(arrangement, application, (Tensor(NDIM), Tensor(NDIM)), kernel_name="ntops_lab_feature_alpha_dropout")

def run(*inputs, p=0.5, training=False, inplace=False):
    (x,) = inputs
    if training and p != 0.0:
        raise ValueError("feature_alpha_dropout currently supports training=False or p=0.0 deterministic identity only")
    # With training disabled (or p == 0) PyTorch's dropout returns the input
    # itself.  Alias it instead of copying the whole tensor through a kernel.
    return x
