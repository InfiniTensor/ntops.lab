import functools

import torch
import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor

# Each program covers this many elements; with ``channels`` known at make time
# the row count is chosen so the tile is ~1024 elements, which is where the
# C500 stops being launch-bound (a one-row tile launches 8x more programs).
TILE_ELEMENTS = 1024


def arrangement(x, running_mean, running_var, weight, bias, out, channels, tile_rows):
    x_arr = x.tile((tile_rows.value, channels.value))
    mean_arr = running_mean.tile((channels.value,)).expand((x_arr.shape[0], -1))
    var_arr = running_var.tile((channels.value,)).expand((x_arr.shape[0], -1))
    weight_arr = weight.tile((channels.value,)).expand((x_arr.shape[0], -1))
    bias_arr = bias.tile((channels.value,)).expand((x_arr.shape[0], -1))
    return (
        x_arr,
        mean_arr,
        var_arr,
        weight_arr,
        bias_arr,
        out.tile((tile_rows.value, channels.value)),
        channels,
        tile_rows,
    )


def application(x, running_mean, running_var, weight, bias, out, channels, tile_rows):
    out = (x - running_mean) * ntl.rsqrt(running_var + 1.0e-5) * weight + bias


@functools.cache
def _kernel(channels):
    tile_rows = max(1, TILE_ELEMENTS // channels)
    channels_tensor = Tensor(0, constexpr=True, value=channels, name="channels")
    tile_rows_tensor = Tensor(0, constexpr=True, value=tile_rows, name="tile_rows")
    return ninetoothed.make(
        arrangement,
        application,
        (
            Tensor(2),
            Tensor(1),
            Tensor(1),
            Tensor(1),
            Tensor(1),
            Tensor(2),
            channels_tensor,
            tile_rows_tensor,
        ),
        kernel_name=f"ntops_lab_batch_norm_c{channels}_r{tile_rows}",
    )


def run(*inputs):
    x, running_mean, running_var, weight, bias = inputs
    out = torch.empty_like(x)
    channels = x.shape[-1]
    _kernel(channels)(x, running_mean, running_var, weight, bias, out, channels,
                      max(1, TILE_ELEMENTS // channels))
    return out