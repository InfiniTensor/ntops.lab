import torch
import ninetoothed
from ninetoothed import Tensor, block_size

BLOCK_SIZE = block_size()

def arrangement(x, out):
    return x.tile((BLOCK_SIZE,)), out.tile((BLOCK_SIZE,))

def application(x, out):
    out = x

kernel = ninetoothed.make(arrangement, application, (Tensor(1), Tensor(1)), kernel_name="ntops_lab_positive")

def run(*inputs):
    x, = inputs
    # torch.positive is an alias, not a copy.  Match it instead of launching
    # a bandwidth-bound identity kernel.
    return x
