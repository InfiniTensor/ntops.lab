import torch
import ninetoothed
from ninetoothed import Tensor, block_size

BLOCK = block_size()
NDIM = 5

def arrangement(x, out):
    return x.flatten().tile((BLOCK,)), out.flatten().tile((BLOCK,))

def application(x, out):
    out = x

kernel = ninetoothed.make(arrangement, application, (Tensor(NDIM), Tensor(NDIM)), kernel_name="ntops_lab_dropout3d")

def run(*inputs, p=0.5, training=False, inplace=False):
    (x,) = inputs
    if training and p != 0.0:
        raise ValueError("dropout3d currently supports training=False or p=0.0 deterministic identity only")
    # With training disabled (or p == 0) PyTorch's dropout returns the input
    # itself.  Alias it instead of copying the whole tensor through a kernel.
    return x
