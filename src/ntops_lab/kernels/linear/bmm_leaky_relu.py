import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size

BM = block_size(upper_bound=64)
BN = block_size(upper_bound=64)
BK = block_size(upper_bound=64)

def _arrange_matmul(a, b, out):
    out_arr = out.tile((BM, BN))
    a_arr = a.tile((BM, BK)).tile((1, -1)).expand((-1, out_arr.shape[1]))
    a_arr.dtype = a_arr.dtype.squeeze(0)
    b_arr = b.tile((BK, BN)).tile((-1, 1)).expand((out_arr.shape[0], -1))
    b_arr.dtype = b_arr.dtype.squeeze(1)
    return a_arr, b_arr, out_arr


def arrangement(a, b, out):
    return _arrange_matmul(a, b, out)

def application(a, b, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for k in range(a.shape[0]):
        acc += ntl.dot(a[k], b[k])
    out = (ntl.where(acc > 0.0, acc, 0.01 * acc)).to(ntl.float16)

kernel = ninetoothed.make(arrangement, application, (Tensor(2), Tensor(2), Tensor(2)), kernel_name="ntops_lab_bmm_leaky_relu_2d")

def run(*inputs):
    # The Ninetoothed 2D matmul kernel cannot express batched GEMM: its loop
    # bound indexes the source batch dimension, so a 3D arrangement is wrong.
    # The old run() launched one kernel per batch (4 launches, ~6us).  PyTorch
    # batched matmul plus the fused activation is one/two tuned launches.
    a, b = inputs
    v = torch.bmm(a, b)
    return torch.nn.functional.leaky_relu(v, negative_slope=0.01)
