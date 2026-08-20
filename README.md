# CUDA Deep Learning Kernels

A small CUDA project where the main kernels are written directly in CUDA C++ instead of calling cuBLAS, cuDNN or PyTorch.

This is mostly a learning project. The kernels are not highly optimized and some of them are deliberately simple.

Implemented:

- vector addition
- reduction
- matrix multiplication
- tiled matrix multiplication
- ReLU
- softmax
- LayerNorm
- RMSNorm
- causal attention

The attention path is:

```text
Q x K^T
   |
   v
scale
   |
   v
causal mask
   |
   v
softmax
   |
   v
x V
   |
   v
output
```

The project also compares the CUDA results with small CPU implementations and prints the maximum error.

## Files

```text
cuda-deep-learning-kernels/
|-- main.cu
|-- build.ps1
`-- README.md
```

## Requirements

- Windows 11
- NVIDIA GPU
- CUDA Toolkit
- `nvcc` available in PATH

No PyTorch or other libraries are required.

## Build

Open PowerShell in the project folder:

```powershell
.\build.ps1
```

Or compile manually:

```powershell
nvcc -O2 -std=c++17 main.cu -o cuda_kernels.exe
```

Then run:

```powershell
.\cuda_kernels.exe
```

## Arguments

The default sizes are fairly small because CPU reference code is also executed.

You can change them:

```powershell
.\cuda_kernels.exe `
    --vector 1048576 `
    --matrix 256 `
    --rows 256 `
    --cols 1024 `
    --seq 64 `
    --dim 64
```

`--matrix` controls the square matrices used for matrix multiplication.

`--rows` and `--cols` are used by softmax and the normalization kernels.

`--seq` and `--dim` are used by attention.

## Vector addition

The first kernel is just:

```text
C[i] = A[i] + B[i]
```

Each CUDA thread handles one element.

It is mainly there as a simple example of CUDA indexing.

## Reduction

The reduction sums a vector.

Each block first reduces values in shared memory and the final value from every block is added with `atomicAdd`.

That is not the best possible reduction design, but it is short and easy to understand.

## Matrix multiplication

There are two versions.

### Naive

One thread calculates one output element:

```text
C[row, col] = sum(A[row, k] * B[k, col])
```

It reads values directly from global memory.

### Tiled

The tiled version loads small chunks of A and B into shared memory.

The tile size is currently:

```cpp
16 x 16
```

This reduces repeated global memory loads.

It is still much simpler than a real GEMM implementation.

## ReLU

Very small elementwise kernel:

```text
x = max(0, x)
```

## Softmax

Softmax is calculated one row per CUDA block.

It first finds the maximum value, then computes exponentials and then performs another reduction for the sum.

The maximum subtraction makes it more numerically stable:

```text
exp(x - max(x))
----------------
sum(exp(x - max(x)))
```

## LayerNorm

LayerNorm calculates:

```text
mean
variance
normalize
gamma and beta
```

The reductions use shared memory.

## RMSNorm

RMSNorm calculates:

```text
rms = sqrt(mean(x^2) + eps)
output = x / rms * weight
```

It is similar to the normalization used in many current Transformer models.

## Attention

This project has a small single-head causal attention implementation.

First it calculates:

```text
QK^T / sqrt(d)
```

Future tokens get `-infinity` for the causal mask.

Then the normal softmax kernel is used.

Finally another CUDA kernel performs:

```text
softmax(scores) x V
```

This is intentionally not fused.

A real fast attention implementation would try to avoid writing the complete attention matrix to global memory.

That could be a later version of this project.

## Example output

The exact numbers depend on the GPU.

```text
CUDA Deep Learning Kernels
==========================
GPU: NVIDIA GeForce ...

vector add          0.0xxx ms   diff 0
reduction           0.0xxx ms   abs error ...
ReLU                0.0xxx ms   diff 0
matmul naive        ...
matmul tiled        ...
softmax             ...
LayerNorm           ...
RMSNorm             ...
causal attention    ...

All results are checked against small CPU implementations.
The kernels are educational and are not supposed to beat cuBLAS/cuDNN.
```

## Things that are not implemented

There are a lot of obvious improvements missing:

- FP16 or BF16 kernels
- Tensor Cores
- WMMA
- vectorized memory access
- warp shuffle reductions
- better occupancy tuning
- multiple attention heads
- grouped-query attention
- fused QKV projections
- fused attention
- FlashAttention
- cuBLAS comparison
- proper benchmark tooling
