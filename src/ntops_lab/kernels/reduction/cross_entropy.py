import functools

import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


@functools.cache
def _class_ids(classes, device, dtype):
    """Reuse the per-class index row instead of rebuilding it every call."""
    return torch.arange(classes, device=device, dtype=dtype).view(1, classes)


@functools.cache
def _kernel(classes):
    def arrangement(x_for_logsumexp, x_for_gather, target_ids, class_ids, out):
        return x_for_logsumexp.tile((1, classes)), x_for_gather.tile((1, classes)), target_ids.tile((1, classes)), class_ids.tile((1, classes)), out.tile((1,))

    def application(x_for_logsumexp, x_for_gather, target_ids, class_ids, out):
        maximum = ntl.max(x_for_logsumexp, axis=1)
        log_z = maximum + ntl.log(ntl.sum(ntl.exp(x_for_logsumexp - maximum[:, None]), axis=1))
        selected = ntl.sum(ntl.where(target_ids == class_ids, x_for_gather, 0.0), axis=1)
        out = log_z - selected

    return ninetoothed.make(
        arrangement,
        application,
        (Tensor(2, other=float("-inf")), Tensor(2), Tensor(2), Tensor(2), Tensor(1)),
        kernel_name=f"ntops_lab_cross_entropy_c{classes}",
        max_num_configs=1,
    )


def run(*inputs):
    x, target = inputs
    classes = x.shape[1]
    target_ids = target.view(-1, 1).expand(-1, classes)
    class_ids = _class_ids(classes, target.device, target.dtype).expand(x.shape[0], -1)
    out = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
    _kernel(classes)(x, x, target_ids, class_ids, out)
    return out
