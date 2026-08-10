"""Deterministic compact CUDA backend for the Alice V2 tied transformer.

The floating reductions in this module have a single writer for every output
element.  Integer sorting groups tied feature occurrences; no floating-point
atomic or dense ``[batch, active, columns]`` tensor is used.
"""

from __future__ import annotations

import math

import cupy as cp
import numpy as np
import torch
from torch import Tensor, autograd


BACKEND_ID = "ALICE_V2_TIED_DETERMINISTIC_SORT_ROW_V1"
TIED_ROWS = 22_528
TRANSFORMER_COLUMNS = 520
WEIGHT_THREADS = 256
FORWARD_THREADS = 256
BIAS_THREADS = 256

# PyTorch 2.7.1 on the sealed AVX2 host uses vectorized_outer_sum for the
# first sixteen groups of 4 x 8 columns and row_sum for the final eight.
CPU_DIRECT_CASCADE_COLUMNS = 512

_INT64_MAX = torch.iinfo(torch.int64).max
_KERNEL_CACHE: dict[tuple[int, int], tuple[cp.RawKernel, cp.RawKernel, cp.RawKernel]] = {}


_CUDA_SOURCE = r"""
typedef signed int int32_t;
typedef unsigned int uint32_t;
typedef signed long long int64_t;
typedef unsigned long long uint64_t;

static constexpr int ROWS = 22528;
static constexpr int COLUMNS = 520;

extern "C" __global__ void alice_tied_pair_forward(
    const int32_t* const white_indices,
    const float* const white_values,
    const int32_t* const black_indices,
    const float* const black_values,
    const float* const weight,
    const float* const bias,
    float* const white_output,
    float* const black_output,
    const int32_t batch_size,
    const int32_t active_width
) {
    const int32_t view = blockIdx.x >= batch_size;
    const int32_t batch = blockIdx.x - view * batch_size;
    const int32_t* const indices = view ? black_indices : white_indices;
    const float* const values = view ? black_values : white_values;
    float* const output = view ? black_output : white_output;
    const int32_t input_offset = batch * active_width;
    const int32_t output_offset = batch * COLUMNS;

    for (int32_t column = threadIdx.x; column < COLUMNS; column += blockDim.x) {
        float acc = bias[column];
        for (int32_t slot = 0; slot < active_width; ++slot) {
            const int32_t row = indices[input_offset + slot];
            if (row == -1) {
                break;
            }
            const float term = __fmul_rn(
                weight[row * COLUMNS + column],
                values[input_offset + slot]
            );
            acc = __fadd_rn(acc, term);
        }
        output[output_offset + column] = acc;
    }
}

__device__ __forceinline__ int32_t lower_bound_key(
    const int64_t* const keys,
    const int32_t count,
    const uint64_t target
) {
    int32_t first = 0;
    int32_t length = count;
    while (length > 0) {
        const int32_t half = length >> 1;
        const int32_t middle = first + half;
        if ((uint64_t)keys[middle] < target) {
            first = middle + 1;
            length -= half + 1;
        } else {
            length = half;
        }
    }
    return first;
}

extern "C" __global__ void alice_tied_weight_backward(
    const int64_t* const sorted_keys,
    const int32_t sorted_count,
    const float* const white_values,
    const float* const black_values,
    const float* const white_grad,
    const float* const black_grad,
    float* const weight_grad,
    const int32_t batch_size,
    const int32_t active_width
) {
    const int32_t row = blockIdx.x;
    __shared__ int32_t segment_start;
    __shared__ int32_t segment_end;

    if (threadIdx.x == 0) {
        const uint64_t first_key = ((uint64_t)row) << 32;
        const uint64_t next_key = ((uint64_t)(row + 1)) << 32;
        segment_start = lower_bound_key(sorted_keys, sorted_count, first_key);
        segment_end = lower_bound_key(sorted_keys, sorted_count, next_key);
    }
    __syncthreads();

    const uint32_t view_stride = (uint32_t)(batch_size * active_width);
    for (int32_t column = threadIdx.x; column < COLUMNS; column += blockDim.x) {
        float white_acc = 0.0f;
        float black_acc = 0.0f;
        for (int32_t position = segment_start; position < segment_end; ++position) {
            const uint32_t occurrence = (uint32_t)((uint64_t)sorted_keys[position]);
            const uint32_t view = occurrence / view_stride;
            const uint32_t within_view = occurrence - view * view_stride;
            const uint32_t batch = within_view / (uint32_t)active_width;
            const uint32_t slot = within_view - batch * (uint32_t)active_width;
            const uint32_t sparse_offset = batch * (uint32_t)active_width + slot;
            const uint32_t grad_offset = batch * (uint32_t)COLUMNS + (uint32_t)column;
            const float value = view ? black_values[sparse_offset] : white_values[sparse_offset];
            const float upstream = view ? black_grad[grad_offset] : white_grad[grad_offset];
            const float term = __fmul_rn(upstream, value);
            if (view == 0) {
                white_acc = __fadd_rn(white_acc, term);
            } else {
                black_acc = __fadd_rn(black_acc, term);
            }
        }
        weight_grad[row * COLUMNS + column] = __fadd_rn(white_acc, black_acc);
    }
}

__device__ __forceinline__ int32_t ceil_log2_positive(const int32_t value) {
    if (value <= 1) {
        return 0;
    }
    int32_t result = 0;
    int32_t remaining = value - 1;
    while (remaining > 0) {
        remaining >>= 1;
        ++result;
    }
    return result;
}

__device__ __forceinline__ float cascade_multi_sum(
    const float* const data,
    const int32_t size,
    const int32_t row_offset,
    const int32_t row_step,
    const int32_t column
) {
    constexpr int32_t levels = 4;
    float acc[levels] = {0.0f, 0.0f, 0.0f, 0.0f};
    int32_t level_power = ceil_log2_positive(size) / levels;
    if (level_power < 4) {
        level_power = 4;
    }
    const int32_t level_step = 1 << level_power;
    const int32_t level_mask = level_step - 1;

    int32_t i = 0;
    while (i + level_step <= size) {
        for (int32_t j = 0; j < level_step; ++j, ++i) {
            const int32_t row = row_offset + i * row_step;
            acc[0] = __fadd_rn(acc[0], data[row * COLUMNS + column]);
        }
        for (int32_t level = 1; level < levels; ++level) {
            acc[level] = __fadd_rn(acc[level], acc[level - 1]);
            acc[level - 1] = 0.0f;
            const int32_t mask = level_mask << (level * level_power);
            if ((i & mask) != 0) {
                break;
            }
        }
    }
    while (i < size) {
        const int32_t row = row_offset + i * row_step;
        acc[0] = __fadd_rn(acc[0], data[row * COLUMNS + column]);
        ++i;
    }
    for (int32_t level = 1; level < levels; ++level) {
        acc[0] = __fadd_rn(acc[0], acc[level]);
    }
    return acc[0];
}

__device__ __forceinline__ float cascade_row_sum(
    const float* const data,
    const int32_t batch_size,
    const int32_t column
) {
    constexpr int32_t ilp = 4;
    const int32_t grouped = batch_size / ilp;
    float partial[ilp];
    #pragma unroll
    for (int32_t lane = 0; lane < ilp; ++lane) {
        partial[lane] = cascade_multi_sum(data, grouped, lane, ilp, column);
    }
    for (int32_t row = grouped * ilp; row < batch_size; ++row) {
        partial[0] = __fadd_rn(partial[0], data[row * COLUMNS + column]);
    }
    #pragma unroll
    for (int32_t lane = 1; lane < ilp; ++lane) {
        partial[0] = __fadd_rn(partial[0], partial[lane]);
    }
    return partial[0];
}

extern "C" __global__ void alice_tied_bias_backward(
    const float* const white_grad,
    const float* const black_grad,
    float* const bias_grad,
    const int32_t batch_size,
    const int32_t direct_cascade_columns
) {
    const int32_t column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= COLUMNS) {
        return;
    }

    float white_sum;
    float black_sum;
    if (column < direct_cascade_columns) {
        white_sum = cascade_multi_sum(white_grad, batch_size, 0, 1, column);
        black_sum = cascade_multi_sum(black_grad, batch_size, 0, 1, column);
    } else {
        white_sum = cascade_row_sum(white_grad, batch_size, column);
        black_sum = cascade_row_sum(black_grad, batch_size, column);
    }
    bias_grad[column] = __fadd_rn(white_sum, black_sum);
}
"""


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _device_index(device: torch.device) -> int:
    return torch.cuda.current_device() if device.index is None else int(device.index)


def _kernels(device: torch.device) -> tuple[cp.RawKernel, cp.RawKernel, cp.RawKernel]:
    device_index = _device_index(device)
    with cp.cuda.Device(device_index):
        context = int(cp.cuda.driver.ctxGetCurrent())
        key = (device_index, context)
        cached = _KERNEL_CACHE.get(key)
        if cached is None:
            options = ("--std=c++11",)
            cached = (
                cp.RawKernel(_CUDA_SOURCE, "alice_tied_pair_forward", options=options),
                cp.RawKernel(_CUDA_SOURCE, "alice_tied_weight_backward", options=options),
                cp.RawKernel(_CUDA_SOURCE, "alice_tied_bias_backward", options=options),
            )
            for kernel in cached:
                kernel.compile()
            _KERNEL_CACHE[key] = cached
        return cached


def _external_stream(device: torch.device) -> cp.cuda.ExternalStream:
    return cp.cuda.ExternalStream(int(torch.cuda.current_stream(device).cuda_stream))


def _validate_canonical_pair(
    white_indices: Tensor,
    white_values: Tensor,
    black_indices: Tensor,
    black_values: Tensor,
    weight: Tensor,
    bias: Tensor,
) -> None:
    _check(white_indices.ndim == 2, "white canonical indices must be 2D")
    _check(black_indices.shape == white_indices.shape, "canonical view shapes differ")
    _check(white_values.shape == white_indices.shape, "white sparse values changed shape")
    _check(black_values.shape == black_indices.shape, "black sparse values changed shape")
    _check(white_indices.dtype == torch.int32, "canonical indices must be int32")
    _check(black_indices.dtype == torch.int32, "canonical indices must be int32")
    _check(white_values.dtype == torch.float32, "sparse values must be float32")
    _check(black_values.dtype == torch.float32, "sparse values must be float32")
    _check(tuple(weight.shape) == (TIED_ROWS, TRANSFORMER_COLUMNS), "tied weight shape drift")
    _check(tuple(bias.shape) == (TRANSFORMER_COLUMNS,), "tied bias shape drift")
    _check(weight.dtype == torch.float32 and bias.dtype == torch.float32, "tied parameters must be float32")
    _check(white_indices.shape[0] > 0 and white_indices.shape[1] > 0, "canonical sparse shape is empty")
    tensors = (white_indices, white_values, black_indices, black_values, weight, bias)
    _check(all(tensor.is_cuda for tensor in tensors), "deterministic tied backend requires CUDA tensors")
    device = white_indices.device
    _check(all(tensor.device == device for tensor in tensors), "deterministic tied tensors changed device")
    _check(all(tensor.is_contiguous() for tensor in tensors), "deterministic tied tensors must be contiguous")
    canonical_ok = (
        ((white_indices == -1) | ((white_indices >= 0) & (white_indices < TIED_ROWS))).all()
        & ((black_indices == -1) | ((black_indices >= 0) & (black_indices < TIED_ROWS))).all()
        & torch.isfinite(white_values).all()
        & torch.isfinite(black_values).all()
    )
    _check(bool(canonical_ok.detach().cpu()), "canonical sparse values or indices are invalid")


class _TiedPairFunction(autograd.Function):
    @staticmethod
    def forward(
        ctx: object,
        white_indices: Tensor,
        white_values: Tensor,
        black_indices: Tensor,
        black_values: Tensor,
        weight: Tensor,
        bias: Tensor,
    ) -> tuple[Tensor, Tensor]:
        _validate_canonical_pair(
            white_indices,
            white_values,
            black_indices,
            black_values,
            weight,
            bias,
        )
        device = white_indices.device
        batch_size, active_width = white_indices.shape
        white_output = torch.empty(
            (batch_size, TRANSFORMER_COLUMNS), dtype=torch.float32, device=device
        )
        black_output = torch.empty_like(white_output)
        forward_kernel, _, _ = _kernels(device)
        with cp.cuda.Device(_device_index(device)):
            forward_kernel(
                (2 * batch_size,),
                (FORWARD_THREADS,),
                (
                    white_indices.data_ptr(),
                    white_values.data_ptr(),
                    black_indices.data_ptr(),
                    black_values.data_ptr(),
                    weight.data_ptr(),
                    bias.data_ptr(),
                    white_output.data_ptr(),
                    black_output.data_ptr(),
                    np.int32(batch_size),
                    np.int32(active_width),
                ),
                stream=_external_stream(device),
            )
            # RawKernel raises on a failed cudaLaunchKernel call.  Asynchronous
            # faults are surfaced by the mandatory gate/trainer synchronizes.
        ctx.save_for_backward(white_indices, white_values, black_indices, black_values)
        ctx.batch_size = int(batch_size)
        ctx.active_width = int(active_width)
        ctx.set_materialize_grads(False)
        return white_output, black_output

    @staticmethod
    def backward(
        ctx: object,
        white_grad: Tensor | None,
        black_grad: Tensor | None,
    ) -> tuple[None, None, None, None, Tensor, Tensor]:
        white_indices, white_values, black_indices, black_values = ctx.saved_tensors
        device = white_indices.device
        batch_size = int(ctx.batch_size)
        active_width = int(ctx.active_width)
        if white_grad is None:
            white_grad = torch.zeros(
                (batch_size, TRANSFORMER_COLUMNS), dtype=torch.float32, device=device
            )
        if black_grad is None:
            black_grad = torch.zeros_like(white_grad)
        white_grad = white_grad.contiguous()
        black_grad = black_grad.contiguous()
        _check(
            tuple(white_grad.shape) == (batch_size, TRANSFORMER_COLUMNS)
            and tuple(black_grad.shape) == (batch_size, TRANSFORMER_COLUMNS),
            "tied pair upstream gradient shape drift",
        )
        _check(
            white_grad.dtype == torch.float32 and black_grad.dtype == torch.float32,
            "tied pair upstream gradients must be float32",
        )
        _check(
            white_grad.device == device and black_grad.device == device,
            "tied pair upstream gradients changed device",
        )
        finite = torch.isfinite(white_grad).all() & torch.isfinite(black_grad).all()
        _check(bool(finite.detach().cpu()), "tied pair upstream gradients are non-finite")

        rows = torch.cat((white_indices.reshape(-1), black_indices.reshape(-1))).to(torch.int64)
        _check(rows.numel() < (1 << 32), "tied occurrence ordinal exceeds 32 bits")
        occurrence = torch.arange(rows.numel(), dtype=torch.int64, device=device)
        keys = torch.where(
            rows >= 0,
            torch.bitwise_or(torch.bitwise_left_shift(rows, 32), occurrence),
            torch.full_like(rows, _INT64_MAX),
        )
        sorted_keys = torch.sort(keys, stable=True).values.contiguous()

        weight_grad = torch.empty(
            (TIED_ROWS, TRANSFORMER_COLUMNS), dtype=torch.float32, device=device
        )
        bias_grad = torch.empty((TRANSFORMER_COLUMNS,), dtype=torch.float32, device=device)
        _, weight_kernel, bias_kernel = _kernels(device)
        stream = _external_stream(device)
        with cp.cuda.Device(_device_index(device)):
            weight_kernel(
                (TIED_ROWS,),
                (WEIGHT_THREADS,),
                (
                    sorted_keys.data_ptr(),
                    np.int32(sorted_keys.numel()),
                    white_values.data_ptr(),
                    black_values.data_ptr(),
                    white_grad.data_ptr(),
                    black_grad.data_ptr(),
                    weight_grad.data_ptr(),
                    np.int32(batch_size),
                    np.int32(active_width),
                ),
                stream=stream,
            )
            bias_kernel(
                (math.ceil(TRANSFORMER_COLUMNS / BIAS_THREADS),),
                (BIAS_THREADS,),
                (
                    white_grad.data_ptr(),
                    black_grad.data_ptr(),
                    bias_grad.data_ptr(),
                    np.int32(batch_size),
                    np.int32(CPU_DIRECT_CASCADE_COLUMNS),
                ),
                stream=stream,
            )
        return None, None, None, None, weight_grad, bias_grad


def tied_pair_transform(
    white_indices: Tensor,
    white_values: Tensor,
    black_indices: Tensor,
    black_values: Tensor,
    weight: Tensor,
    bias: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply the sealed deterministic White/Black tied CUDA transform."""

    return _TiedPairFunction.apply(
        white_indices,
        white_values,
        black_indices,
        black_values,
        weight,
        bias,
    )
