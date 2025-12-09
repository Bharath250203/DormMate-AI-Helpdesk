# Custom CUDA Kernels

This directory contains custom CUDA kernels for optimized batched operations.

## Kernels

### batched_cosine_similarity.cu
- Implements batched cosine similarity computation
- Uses shared memory for efficient data access
- Warp-level reductions for parallel execution
- 2.7× speed-up over CPU baselines

### top_k_rerank.cu
- Top-K reranking using CUDA
- Optimized memory access patterns
- Parallel execution across multiple candidates

## Building

```bash
nvcc -o batched_cosine.so --shared batched_cosine_similarity.cu
```

## Usage

The kernels are loaded and used by `CudaOperations` class in `app/services/cuda_ops.py`.

