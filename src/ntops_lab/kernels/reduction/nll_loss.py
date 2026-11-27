import functools

import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


@functools.cache
def _kernel(classes):
    def arrangement(x, target, out):
        return x, target.tile((1,)), out.tile((1,))

    def application(x, target, out):
        # Direct gather of the target class log-probability instead of the
        # one-hot reduction ``sum(x * (target_ids == class_ids))`` that
        # scanned all classes for every row.
        selected = ntl.load(
            x.data_ptr()
            + target.offsets(0) * x.stride(0)
            + target * x.stride(1)
        )
        out = 0.0 - selected

    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2), Tensor(1), Tensor(1)),
        kernel_name=f"ntops_lab_nll_loss_c{classes}",
        max_num_configs=1,
    )


def run(*inputs):
    x, target = inputs
    classes = x.shape[1]
    out = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
    _kernel(classes)(x, target, out)
    return out
