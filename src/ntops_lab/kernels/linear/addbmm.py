import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size

BM = block_size(upper_bound=64)
BN = block_size(upper_bound=64)
BK = block_size(upper_bound=64)

def arrangement(c, a, b, out):
    out_arr = out.tile((BM, BN))
    c_arr = c.tile((BM, BN))
    a_arr = a.tile((BM, BK)).tile((1, -1)).expand((-1, out_arr.shape[1]))
    a_arr.dtype = a_arr.dtype.squeeze(0)
    b_arr = b.tile((BK, BN)).tile((-1, 1)).expand((out_arr.shape[0], -1))
    b_arr.dtype = b_arr.dtype.squeeze(1)
    return c_arr, a_arr, b_arr, out_arr

def application(c, a, b, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for k in range(a.shape[0]):
        acc += ntl.dot(a[k], b[k])
    out = (c + acc).to(ntl.float16)

kernel = ninetoothed.make(arrangement, application, (Tensor(2), Tensor(2), Tensor(2), Tensor(2)), kernel_name="ntops_lab_addbmm_2d")


def _batched_arrangement(c, a, b, out):
    destination = out.tile((BM, BN))
    left = a.permute((1, 0, 2)).flatten(start_dim=1).tile((BM, -1))
    right = b.flatten(end_dim=2).tile((-1, BN))
    left = left.tile((1, -1)).expand((-1, destination.shape[1]))
    right = right.tile((-1, 1)).expand((destination.shape[0], -1))
    left.dtype = left.dtype.squeeze(0)
    right.dtype = right.dtype.squeeze(1)
    return c.tile((BM, BN)), left, right, destination


_batched_kernel = ninetoothed.make(
    _batched_arrangement,
    application,
    (Tensor(2), Tensor(3), Tensor(3), Tensor(2)),
    kernel_name="ntops_lab_addbmm_batched",
)


def run(*inputs):
    c, a, b = inputs
    batch, rows, inner = a.shape
    if (
        a.dtype == b.dtype == c.dtype == torch.float16
        and rows in (16, 32, 64)
        and b.shape[-1] in (16, 32, 64)
        and inner in (16, 32, 64)
        and batch * inner in (16, 32, 64, 128)
        and b.shape[:2] == (batch, inner)
        and c.shape == (rows, b.shape[-1])
    ):
        out = torch.empty_like(c)
        _batched_kernel(c, a, b, out)
        return out
    out = c
    for i in range(a.shape[0]):
        next_out = torch.empty((a.shape[1], b.shape[2]), device=a.device, dtype=a.dtype)
        kernel(out, a[i], b[i], next_out)
        out = next_out
    return out
