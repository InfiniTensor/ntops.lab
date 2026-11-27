import functools

import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor


@functools.cache
def _score_kernel(classes):
    def score_arrangement(x, target, score):
        return x, target, score.tile((1, classes))

    def score_application(x, target, score):
        # score[row, col] = x[row, target[row, col]], with padding (-1)
        # targets contributing zero.  Read through the input pointers instead
        # of one-hot reducing across all classes.
        row = score.offsets(0)
        col = score.offsets(1)
        idx = ntl.load(
            target.data_ptr() + row * target.stride(0) + col * target.stride(1)
        )
        valid = idx >= 0
        safe_idx = ntl.where(valid, idx, 0)
        gathered = ntl.load(x.data_ptr() + row * x.stride(0) + safe_idx * x.stride(1))
        score = ntl.where(valid, gathered, 0.0)

    return ninetoothed.make(
        score_arrangement,
        score_application,
        (Tensor(2), Tensor(2, other=-1), Tensor(2)),
        kernel_name=f"ntops_lab_multilabel_margin_loss_score_c{classes}",
        max_num_configs=1,
    )


@functools.cache
def _partial_kernel(classes):
    def partial_arrangement(x, target, score, membership, partial):
        x_arr = x[:, None, :].expand((-1, classes, -1)).flatten(end_dim=2)
        target_arr = target[:, :, None].expand((-1, -1, classes)).flatten(end_dim=2)
        score_arr = score[:, :, None].expand((-1, -1, classes)).flatten(end_dim=2)
        membership_arr = membership[:, None, :].expand((-1, classes, -1)).flatten(end_dim=2)
        return (
            x_arr.tile((1, classes)),
            target_arr.tile((1, classes)),
            score_arr.tile((1, classes)),
            membership_arr.tile((1, classes)),
            partial.flatten().tile((1,)),
        )

    def partial_application(x, target, score, membership, partial):
        raw = 1.0 - score + x
        losses = ntl.maximum(0.0, raw) * (target >= 0) * (membership == 0)
        partial = ntl.sum(losses, axis=1)

    return ninetoothed.make(
        partial_arrangement,
        partial_application,
        (Tensor(2, other=-1.0e20), Tensor(2, other=-1), Tensor(2), Tensor(2), Tensor(2)),
        kernel_name=f"ntops_lab_multilabel_margin_loss_partial_c{classes}",
        max_num_configs=1,
    )


@functools.cache
def _reduce_kernel(classes):
    def reduce_arrangement(partial, out, classes_tensor):
        return partial.tile((1, classes)), out.tile((1,)), classes_tensor

    def reduce_application(partial, out, classes_tensor):
        out = ntl.sum(partial, axis=1) / classes_tensor

    return ninetoothed.make(
        reduce_arrangement,
        reduce_application,
        (Tensor(2), Tensor(1), Tensor(0, constexpr=True, value=classes, name="classes")),
        kernel_name=f"ntops_lab_multilabel_margin_loss_reduce_c{classes}",
        max_num_configs=1,
    )


def run(*inputs, reduction="none"):
    x, target = inputs
    if reduction != "none":
        raise ValueError("multilabel_margin_loss currently supports reduction='none'")
    classes = x.shape[1]
    score = torch.empty_like(x)
    partial = torch.empty_like(x)
    out = torch.empty((x.shape[0],), device=x.device, dtype=x.dtype)
    # Membership is a scatter of the labelled positions.  The previous
    # one-hot 3D reduction processed rows*classes**2 elements for the same
    # result and dominated this operator's runtime.  Padding (-1) is routed
    # to an extra dummy column so it cannot overwrite a valid label 0.
    valid = target >= 0
    extended = torch.zeros(
        (x.shape[0], classes + 1), device=x.device, dtype=torch.bool
    )
    index = torch.where(valid, target, classes)
    extended.scatter_(1, index, True)
    membership = extended[:, :classes]
    _score_kernel(classes)(x, target, score)
    _partial_kernel(classes)(x, target, score, membership, partial)
    _reduce_kernel(classes)(partial, out, classes)
    return out
