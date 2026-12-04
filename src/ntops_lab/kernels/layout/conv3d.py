import functools

import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

INPUT_PRECISION_IEEE = 2

def _mm_arrangement(input, other, output, input_precision, block_size_m=32, block_size_n=32, block_size_k=16):
    output_arranged = output.tile((block_size_m, block_size_n))

    input_arranged = input.tile((block_size_m, block_size_k))
    input_arranged = input_arranged.tile((1, -1))
    input_arranged = input_arranged.expand((-1, output_arranged.shape[1]))
    input_arranged.dtype = input_arranged.dtype.squeeze(0)

    other_arranged = other.tile((block_size_k, block_size_n))
    other_arranged = other_arranged.tile((-1, 1))
    other_arranged = other_arranged.expand((output_arranged.shape[0], -1))
    other_arranged.dtype = other_arranged.dtype.squeeze(1)

    return input_arranged, other_arranged, output_arranged, input_precision

def _mm_application(input, other, output, input_precision):
    accumulator = ntl.zeros(output.shape, dtype=ntl.float32)
    if input_precision == 2:
        input_precision_: ntl.constexpr = "ieee"
    else:
        input_precision_: ntl.constexpr = "tf32"
    for k in range(input.shape[0]):
        accumulator += ntl.dot(input[k], other[k], input_precision=input_precision_)
    output = accumulator

# The previous implementation decomposed a 3D convolution into
# out_d * kernel_t separate 2D matmul kernels (9 launches for the benchmark
# shape) plus Python-side accumulation, costing ~61us.  A single fused
# im2col + matmul kernel folds (c, t, r, s) into the reduction dimension of
# one GEMM, so the whole convolution needs only one launch.
def _fused_arrangement(input, weight, bias, output, input_precision):
    # input: (n, c, d, h, w); weight: (k, c, t, r, s); output: (n, k, od, oh, ow)
    input_arranged = input.tile(
        (1, weight.shape[1], *weight.shape[2:]),
        strides=(-1, -1, 1, 1, 1),
        floor_mode=True,
    )
    input_arranged = input_arranged.squeeze(1)
    input_arranged.dtype = input_arranged.dtype.squeeze(0)
    input_arranged = input_arranged.ravel().flatten(end_dim=4).flatten(start_dim=1)

    weight_arranged = weight.flatten(start_dim=1).permute((1, 0))

    output_arranged = output.permute((0, 2, 3, 4, 1)).flatten(end_dim=4)

    # Per-output-channel bias in the same (n*od*oh*ow, k) tile layout as the
    # output, so the epilogue adds it and the operator needs a single launch
    # instead of a second full-tensor ``out += bias``.
    bias_arranged = bias[None, :, None, None, None].expand(
        (
            output.shape[0],
            -1,
            output.shape[2],
            output.shape[3],
            output.shape[4],
        )
    )
    bias_arranged = bias_arranged.permute((0, 2, 3, 4, 1)).flatten(end_dim=4)
    bias_arranged = bias_arranged.tile((32, 32))

    input_arranged, other_arranged, output_arranged, input_precision_arranged = (
        _mm_arrangement(
            input_arranged, weight_arranged, output_arranged, input_precision
        )
    )
    return (
        input_arranged,
        other_arranged,
        bias_arranged,
        output_arranged,
        input_precision_arranged,
    )


def _fused_application(input, weight, bias, output, input_precision):
    accumulator = ntl.zeros(output.shape, dtype=ntl.float32)
    _mm_application(input, weight, accumulator, input_precision)
    output = accumulator + bias


@functools.cache
def _make_fused_kernel():
    return ninetoothed.make(
        _fused_arrangement,
        _fused_application,
        (
            Tensor(5),
            Tensor(5),
            Tensor(1),
            Tensor(5),
            Tensor(0, constexpr=True, value=INPUT_PRECISION_IEEE),
        ),
        kernel_name="ntops_lab_conv3d_fused",
        max_num_configs=1,
    )


# Legacy per-depth 2D decomposition, kept as a fallback for unusual layouts.
def _conv2d_arrangement(input, weight, bias, output, input_precision, pad_h, pad_w):
    input_arranged = input.pad(((0, 0), (0, 0), (pad_h, pad_h), (pad_w, pad_w)))
    input_arranged = input_arranged.tile((1, *weight.shape[1:]), strides=(-1, -1, 1, 1), dilation=(1, 1, 1, 1), floor_mode=True)
    input_arranged = input_arranged.squeeze(1)
    input_arranged.dtype = input_arranged.dtype.squeeze(0)
    input_arranged = input_arranged.ravel()
    input_arranged = input_arranged.flatten(end_dim=3).flatten(start_dim=1)

    weight_arranged = weight.flatten(start_dim=1).permute((1, 0))

    bias_arranged = bias[None, :, None, None].expand((output.shape[0], -1, output.shape[2], output.shape[3]))
    bias_arranged = bias_arranged.permute((0, 2, 3, 1)).flatten(end_dim=3)

    output_arranged = output.permute((0, 2, 3, 1)).flatten(end_dim=3)

    bias_arranged = bias_arranged.tile((32, 32))
    input_arranged, weight_arranged, output_arranged, input_precision_arranged = _mm_arrangement(input_arranged, weight_arranged, output_arranged, input_precision)
    return input_arranged, weight_arranged, bias_arranged, output_arranged, input_precision_arranged

def _conv2d_application(input, weight, bias, output, input_precision):
    mm_output = ntl.zeros(output.shape, dtype=ntl.float32)
    _mm_application(input, weight, mm_output, input_precision)
    output = mm_output + bias

@functools.cache
def _make_conv2d_kernel(pad_h, pad_w):
    tensors = (
        Tensor(4),
        Tensor(4),
        Tensor(1),
        Tensor(4),
        Tensor(0, constexpr=True, value=INPUT_PRECISION_IEEE),
    )
    return ninetoothed.make(
        functools.partial(_conv2d_arrangement, pad_h=pad_h, pad_w=pad_w),
        _conv2d_application,
        tensors,
        kernel_name=f"ntops_lab_conv3d_conv2d_core_{pad_h}_{pad_w}",
        max_num_configs=1,
    )

def _conv2d(input, weight, bias=None, padding=(0, 0)):
    if bias is None:
        bias = torch.zeros((weight.shape[0],), device=input.device, dtype=input.dtype)
    pad_h, pad_w = padding
    n, _, h, w = input.shape
    k, _, r, s = weight.shape
    out_h = h + 2 * pad_h - r + 1
    out_w = w + 2 * pad_w - s + 1
    out = torch.empty((n, k, out_h, out_w), device=input.device, dtype=input.dtype)
    _make_conv2d_kernel(pad_h, pad_w)(input, weight, bias, out, INPUT_PRECISION_IEEE)
    return out


def run(*inputs):
    x, w, b = inputs
    n, _, d, h, ww = x.shape
    k, _, t, r, s = w.shape
    od, oh, ow = d - t + 1, h - r + 1, ww - s + 1
    out = torch.empty((n, k, od, oh, ow), device=x.device, dtype=x.dtype)
    _make_fused_kernel()(x, w, b, out, INPUT_PRECISION_IEEE)
    return out
