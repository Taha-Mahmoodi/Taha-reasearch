# CUDA and GPU Programming Glossary
## Essential Terms and Definitions

---

## Core CUDA Concepts

### Kernel
**Definition**: A function that runs on the GPU, executed by many threads in parallel.
**Key characteristic**: The same kernel code runs on every GPU thread, but with different data.
**Example**: 
```cuda
__global__ void add(int *a, int *b, int *c) {
    int i = threadIdx.x;
    c[i] = a[i] + b[i];  // Each thread runs this
}
```
**See also**: Global function, Device function

### Thread
**Definition**: The smallest unit of execution on a GPU. Thousands or millions run in parallel.
**Key characteristic**: Each thread has its own registers and local memory.
**Identification**: `threadIdx.x`, `threadIdx.y`, `threadIdx.z`
**See also**: Warp, Block, Grid

### Thread Block (Block)
**Definition**: A group of threads that work together and can share fast memory (shared memory).
**Maximum size**: 1024 threads (Ampere), 512 threads (older generations)
**Memory**: ~96KB shared memory per block
**Identification**: `blockIdx.x`, `blockIdx.y`, `blockIdx.z`
**See also**: Thread, Grid, Warp

### Grid
**Definition**: A 2D or 3D arrangement of thread blocks that executes a single kernel.
**Scope**: All blocks in a grid execute the same kernel independently.
**Identification**: `gridDim.x`, `gridDim.y`, `gridDim.z`
**Example**: 32x32 grid = 1024 blocks
**See also**: Block, Thread

### Warp
**Definition**: A group of 32 consecutive threads that execute in lockstep (execute same instruction together).
**NVIDIA specific**: Always 32 threads per warp on all NVIDIA GPUs
**Critical for performance**: Warp divergence (threads taking different paths) causes slowdown
**See also**: Thread, Warp divergence, SIMD

---

## Memory Types and Concepts

### Global Memory
**Definition**: Large, slow memory accessible by all threads on the GPU (~GB size).
**Speed**: ~200-900 GB/s bandwidth (varies by GPU)
**Latency**: ~500-1000 cycles to access
**Use case**: Storing input and output data
**Persistence**: Persists across kernel calls
**See also**: Shared memory, Register, Constant memory

### Shared Memory
**Definition**: Fast memory shared by all threads in a block (~96KB per block on modern GPUs).
**Speed**: ~5000+ GB/s bandwidth (almost register-like)
**Latency**: ~10 cycles to access
**Use case**: Temporary data, reduction operations, matrix tiling
**Critical**: Requires `__syncthreads()` for synchronization
**Allocation**: `__shared__ float arr[1024];`
**See also**: Global memory, Register, Bank conflicts

### Register
**Definition**: Ultra-fast memory local to each thread (64-256 KB per thread).
**Speed**: Zero-latency (within pipeline)
**Limitation**: Limited number per thread (typically 255 registers max)
**Automatic**: Usually allocated automatically by compiler
**Risk**: Spilling (using global memory if run out of registers)
**See also**: Shared memory, Local memory, Occupancy

### Constant Memory
**Definition**: Read-only memory cached for fast access (~64KB total).
**Use case**: Lookup tables, parameters that don't change
**Declared**: `__constant__ float weights[1024];`
**Performance**: Very fast when threads read same value
**See also**: Texture memory, Global memory

### Texture Memory
**Definition**: Specialized memory with 2D caching and interpolation support.
**Use case**: Image processing, 2D data access
**Performance**: Fast for 2D spatial locality
**Legacy**: Less commonly used in modern CUDA
**See also**: Constant memory, Surface memory

### Local Memory
**Definition**: Per-thread memory that looks like registers but spills to global memory.
**Performance**: Very slow (same as global memory)
**Problem**: Usually indicates register pressure
**See also**: Register, Global memory, Occupancy

---

## Synchronization and Execution

### `__syncthreads()`
**Definition**: Barrier that synchronizes all threads in a block.
**Behavior**: All threads wait here until all reach this point.
**Use case**: Ensuring shared memory updates are visible to all threads.
**Performance**: Can create bottleneck if not careful.
**Block scope**: Only synchronizes threads within same block.
**See also**: Atomic operations, Memory barriers

### Atomic Operations
**Definition**: Operations that complete without interference from other threads.
**Examples**: `atomicAdd()`, `atomicMax()`, `atomicCAS()`
**Performance**: Much slower than regular operations (serialize access)
**Use case**: Reduction operations, counters
**Modern**: Fast on Ampere and newer GPUs
**See also**: `__syncthreads()`, Synchronization, Race conditions

### Block-Level Synchronization
**Definition**: Synchronization across all blocks (requires kernel to end and restart).
**Limitation**: Blocks can't directly synchronize with each other.
**Workaround**: Use grid-level sync in newer architectures
**See also**: `__syncthreads()`, Cooperative groups

### Warp-Level Operations
**Definition**: Operations that synchronize within a warp (32 threads).
**Performance**: Faster than block-level synchronization
**Function**: `__syncwarp()`
**Modern**: Shuffle operations (`__shfl_sync()`) for thread communication
**See also**: Shuffle, Warp, SIMD

### Shuffle (Warp Shuffle)
**Definition**: Fast communication between threads in same warp without shared memory.
**Function**: `__shfl_sync(mask, value, lane_id)`
**Performance**: Very fast, no shared memory roundtrip
**Use case**: Parallel reduction within warp
**See also**: Warp-level operations, Shared memory

---

## Performance Metrics

### Occupancy
**Definition**: Percentage of GPU's computational resources being used.
**Formula**: (Active threads) / (Max threads that GPU can run)
**Target**: 50-100% (higher usually better, but not always)
**Factors**: Registers used, shared memory used, thread block size
**Trade-off**: Sometimes reducing occupancy improves memory efficiency
**Calculate**: NVIDIA Occupancy Calculator tool
**See also**: Throughput, Latency, Bandwidth

### Throughput
**Definition**: Number of operations completed per unit time (operations/second).
**Units**: FLOPS (floating point operations per second)
**Importance**: Measure of overall GPU performance
**Peak**: 50-2000 TFLOPS depending on GPU
**See also**: Occupancy, Bandwidth, Latency

### Bandwidth
**Definition**: Amount of data transferred per unit time (GB/s).
**Global memory**: ~200-900 GB/s on modern GPUs
**Shared memory**: ~5000+ GB/s
**PCIe transfer**: ~16-32 GB/s (PCIe 3.0/4.0)
**Calculation**: (Data size) / (Time)
**See also**: Latency, Memory bound, Compute bound

### Latency
**Definition**: Time for single operation to complete (cycles or nanoseconds).
**Global memory**: 500-1000 cycles
**Shared memory**: ~10 cycles
**Registers**: 0 cycles (within pipeline)
**Impact**: Important when parallelism can't hide latency
**See also**: Bandwidth, Throughput, Pipeline

### Utilization
**Definition**: Percentage of peak GPU performance actually achieved.
**Formula**: (Actual FLOPS) / (Peak FLOPS)
**Target**: 80%+ is excellent
**Factors**: Memory bandwidth, instruction mix, cache hits
**Measure**: Use Nsight Compute profiler
**See also**: Occupancy, Roofline model

---

## Kernel Characteristics

### `__global__`
**Definition**: Kernel function that runs on GPU, called from CPU.
**Called from**: CPU code (host)
**Returns**: Always `void`
**Launched**: With `<<<grid, block>>>(args)` syntax
**See also**: `__device__`, `__host__`

### `__device__`
**Definition**: Function that runs on GPU, called from GPU (only from kernels or other device functions).
**Called from**: GPU code only
**Performance**: Can be inlined for better performance
**See also**: `__global__`, `__host__`

### `__host__`
**Definition**: Function that runs on CPU (default if not specified).
**Called from**: CPU code
**Can coexist**: With `__device__` to have both GPU and CPU versions
**See also**: `__device__`, `__global__`

---

## Hardware Architecture

### SM (Streaming Multiprocessor)
**Definition**: Core processing unit of GPU, contains multiple cores and memory.
**Capacity**: Multiple SMs per GPU (32-108 depending on GPU)
**Contents**: Cores, cache, shared memory, registers
**Execution**: Each SM executes thread blocks independently
**See also**: GPU, Core, Warp

### GPU
**Definition**: Graphics Processing Unit optimized for parallel computation.
**Cores**: 1000-10000+ compared to CPU's 4-64
**Memory**: 2GB-80GB depending on model
**Use**: Parallel algorithms, deep learning, scientific computing
**Types**: Consumer (RTX), Professional (A100, H100)
**See also**: CPU, Accelerator

### Compute Capability
**Definition**: Version number indicating GPU architecture features.
**Format**: Major.Minor (e.g., 8.0 for Ampere)
**Importance**: Determines which features and instructions available
**Example**:
  - 5.0 (Maxwell)
  - 6.0 (Pascal)
  - 7.0 (Volta)
  - 8.0 (Ampere)
  - 9.0 (Ada)
**Check**: `nvidia-smi` or `deviceQuery`
**See also**: Architecture, GPU, CUDA

### Tensor Cores
**Definition**: Specialized hardware for matrix operations (mainly 16-bit precision).
**Performance**: 10-100x faster than regular cores for matrix ops
**Use case**: Deep learning (matrix multiply, convolution)
**Precision**: FP32, FP16, BF16, TF32, FP8
**Access**: Via cuBLAS, cuDNN, or direct kernel coding
**See also**: Mixed precision, Matrix multiply, GEMM

### Bank Conflict
**Definition**: Multiple threads trying to access same bank of shared memory simultaneously.
**Result**: Serialized access (multiple passes instead of one)
**Performance**: Can reduce bandwidth by 2-32x
**Solution**: Design access pattern so threads access different banks
**Memory**: Shared memory organized into 32 banks (Ampere and later)
**See also**: Shared memory, Memory access patterns, Coalescing

### Memory Coalescing
**Definition**: Pattern where consecutive threads access consecutive memory addresses.
**Benefit**: Memory accesses are combined into fewer transfers
**Performance**: Can improve bandwidth utilization 10-32x
**Pattern**: Thread 0 reads address 0, Thread 1 reads address 1, etc.
**Anti-pattern**: Thread 0 reads address 1000, Thread 1 reads address 500
**See also**: Memory bandwidth, Global memory, Memory alignment

---

## GPU Models and Families

### Kepler (GTX Titan, GTX 780)
**Year**: 2012-2014
**Compute capability**: 3.0, 3.5
**Memory**: Up to 3GB
**Status**: Very old, rarely used
**See also**: Maxwell, Pascal, Volta

### Maxwell (GTX 750, GTX Titan X)
**Year**: 2014-2016
**Compute capability**: 5.0, 5.2
**Memory**: Up to 12GB
**Performance**: Decent, still used
**See also**: Kepler, Pascal

### Pascal (GTX 1080, Tesla P100)
**Year**: 2016-2017
**Compute capability**: 6.0, 6.1, 6.2
**Memory**: Up to 16GB
**Performance**: Good for inference
**Professional**: Tesla P100 for data centers
**See also**: Maxwell, Volta, Turing

### Volta (Tesla V100)
**Year**: 2017-2019
**Compute capability**: 7.0, 7.2
**Memory**: 16GB or 32GB
**Features**: First production Tensor Cores
**Professional**: Excellent for training
**See also**: Pascal, Turing, Ampere

### Turing (RTX 2080, Tesla T4)
**Year**: 2018-2019
**Compute capability**: 7.5
**Features**: RT cores (raytracing), improved Tensor Cores
**Memory**: 4GB-24GB
**Professional**: T4 common in data centers
**See also**: Volta, Ampere

### Ampere (RTX 30-series, A100)
**Year**: 2020-2022
**Compute capability**: 8.0, 8.6
**Features**: Improved Tensor Cores, sparsity support
**Memory**: 6GB-80GB
**Professional**: A100 standard for AI training
**Current**: Still widely used
**See also**: Turing, Ada

### Ada (RTX 40-series, L40, L40S)
**Year**: 2022-2023
**Compute capability**: 8.9
**Features**: Enhanced Tensor Cores, sparsity
**Memory**: 6GB-48GB
**Professional**: L40 for inference, enterprise
**Current**: Latest NVIDIA architecture
**See also**: Ampere, Hopper

### Hopper (H100, GH100)
**Year**: 2023
**Compute capability**: 9.0
**Features**: Major Tensor Core improvements
**Memory**: 80GB
**Professional**: Enterprise, data centers
**Status**: Newest high-end
**See also**: Ada

---

## Libraries and Tools

### cuBLAS
**Definition**: NVIDIA's library for Basic Linear Algebra operations.
**Use**: Matrix multiply, GEMM, dot product
**Performance**: Highly optimized, near peak GPU performance
**Header**: `#include <cublas_v2.h>`
**Language**: C/C++
**See also**: cuDNN, GEMM

### cuDNN
**Definition**: NVIDIA's library for Deep Neural Network operations.
**Use**: Convolution, pooling, activation, batch normalization
**Performance**: Highly optimized for DL operations
**Versions**: v8+
**Integration**: PyTorch, TensorFlow use it internally
**See also**: cuBLAS, TensorRT

### TensorRT
**Definition**: High-performance inference optimization platform.
**Purpose**: Convert trained models to optimized GPU code
**Performance**: Can achieve 10-40x speedup on inference
**Models**: Supports TensorFlow, PyTorch, ONNX
**Hardware**: Requires NVIDIA GPU
**See also**: cuDNN, ONNX

### Thrust
**Definition**: C++ template library providing GPU algorithms.
**Algorithms**: Sort, scan, reduce, transform
**Interface**: Similar to STL
**Convenience**: Reduces code complexity vs raw CUDA
**Performance**: Usually competitive with hand-written kernels
**Include**: `#include <thrust/device_vector.h>`
**See also**: CUDA, CUB

### CUB
**Definition**: CUDA Unbound library of reusable primitives.
**Purpose**: Building blocks for CUDA algorithms
**Operations**: Reduction, scan, sort, merge
**Performance**: Optimized for different GPUs
**Accuracy**: Used internally by cuDNN, cuBLAS
**See also**: Thrust, CUDA

### NVIDIA Nsight Compute
**Definition**: Interactive profiler for CUDA kernel analysis.
**Metrics**: Memory bandwidth, occupancy, register usage, etc.
**Interface**: Command-line and GUI
**Accuracy**: Very detailed, accurate measurements
**Usage**: `ncu ./program`
**See also**: Nsight Systems, Profiling

### NVIDIA Nsight Systems
**Definition**: System-wide profiler for performance analysis.
**Scope**: GPU + CPU + memory + I/O
**Visualization**: Timeline view of execution
**Usage**: `nsys profile ./program`
**See also**: Nsight Compute, Profiling

---

## Algorithm Concepts

### GEMM (General Matrix Multiply)
**Definition**: Multiply two matrices: C = A×B
**Complexity**: O(N³) operations for N×N matrices
**Importance**: Most common GPU operation in AI
**Optimization**: Matrix tiling, shared memory blocking
**Performance**: Measure in GFLOPS (billions of floating point ops/sec)
**Library**: cuBLAS for optimized implementation
**See also**: Matrix multiply, Tiling

### Convolution
**Definition**: Operation that applies a kernel to spatial data (images).
**Purpose**: Feature extraction in images
**Efficiency**: Can be implemented as GEMM (im2col)
**Parameters**: Kernel size, stride, padding
**Library**: cuDNN for optimized implementation
**See also**: Deconvolution, Pooling

### Reduction
**Definition**: Combining multiple values into single result (sum, max, etc.).
**Complexity**: O(N) reads, O(log N) parallel steps
**Parallel**: Tree-based approach most efficient
**Challenge**: Cross-block synchronization
**Example**: Sum all elements in array
**See also**: Prefix sum, Parallel scan

### Prefix Sum (Scan)
**Definition**: Compute cumulative sum: output[i] = sum(input[0..i]).
**Type**: Inclusive (includes current) or exclusive
**Complexity**: O(N) work in O(log N) time
**Application**: Histogram, radix sort, stream compaction
**See also**: Reduction, Parallel algorithm

### Matrix Tiling
**Definition**: Break large matrix into smaller tiles to fit in shared memory.
**Benefit**: Reduce global memory accesses
**Process**:
  1. Load tile of A and B into shared memory
  2. Compute C_tile = A_tile × B_tile
  3. Accumulate results
  4. Repeat for next tile
**Performance**: Can achieve 80-90% of peak GPU performance
**See also**: GEMM, Shared memory

---

## Programming Techniques

### Coalescing
**Definition**: Ensuring memory accesses from nearby threads are to nearby addresses.
**Pattern**: Thread i reads address base + i
**Benefit**: Multiple small transfers combined into one large transfer
**Impact**: 10-32x bandwidth improvement
**Common mistake**: Strided access (Thread i reads address base + i*stride)
**See also**: Memory bandwidth, Global memory

### Bank Conflict Avoidance
**Definition**: Organizing shared memory access to avoid multiple threads hitting same bank.
**Mechanism**: Shared memory divided into 32 banks (modern GPUs)
**Conflict**: Multiple threads accessing same bank serialize
**Solution**: Pad arrays, transpose data, or offset access patterns
**Performance**: Avoiding conflicts can give 2-32x speedup
**See also**: Shared memory, Bank conflicts

### Register Blocking
**Definition**: Having each thread work on multiple output elements (blocking in registers).
**Benefit**: Reduces global memory bandwidth requirements
**Trade-off**: Uses more registers (lower occupancy)
**Implementation**: Loop over multiple elements per thread
**Performance**: Improves memory efficiency, may reduce occupancy
**See also**: Occupancy, Register, GEMM

### Divergence Avoidance
**Definition**: Ensuring all threads in warp take same control flow path.
**Problem**: If threads diverge, they execute sequentially
**Performance**: Branch divergence can reduce throughput 2-32x
**Example of divergence**:
  ```cuda
  if (threadIdx.x % 2 == 0) {  // DIVERGENCE
      // Some threads do this
  } else {
      // Others do this
  }
  ```
**Solution**: Reorganize code so branching is warp-aligned
**See also**: Warp, Branch, Control flow

### Privatization
**Definition**: Each thread maintains its own copy of data to avoid synchronization.
**Purpose**: Reduce need for atomic operations
**Example**: Each thread has partial sum, then combine at end
**Trade-off**: Uses more memory but avoids atomic operation overhead
**Performance**: Usually 10-100x faster than atomics when possible
**See also**: Atomic operations, Synchronization

### Vectorization
**Definition**: Process multiple elements per memory operation.
**Types**: float4, int4, etc.
**Benefit**: Better bandwidth utilization
**Limitation**: Requires properly aligned data
**Example**: Load 4 floats with one instruction instead of 4
**Performance**: Can improve throughput 2-4x
**See also**: Memory bandwidth, Alignment

---

## Data Types and Precision

### FP32 (Single Precision)
**Definition**: 32-bit floating point (standard C float).
**Range**: ~±10⁻⁴⁵ to ±10³⁸
**Precision**: ~7 decimal digits
**Use**: General computation, default choice
**Hardware**: All GPUs support it
**Memory**: 4 bytes per element
**See also**: FP64, FP16, Mixed precision

### FP64 (Double Precision)
**Definition**: 64-bit floating point (C double).
**Range**: ~±10⁻³²⁴ to ±10³⁰⁸
**Precision**: ~15 decimal digits
**Use**: Scientific computation, when accuracy critical
**Performance**: Much slower than FP32 on most GPUs
**Memory**: 8 bytes per element
**See also**: FP32, Scientific computing

### FP16 (Half Precision)
**Definition**: 16-bit floating point.
**Range**: ~±10⁻⁵ to ±10⁴
**Precision**: ~3-4 decimal digits
**Use**: Deep learning (for speed)
**Performance**: 2-4x faster than FP32 on modern GPUs
**Consideration**: Lower accuracy, careful scaling needed
**Tensor Cores**: Much faster on specialized hardware
**See also**: Mixed precision, TF32, Quantization

### TF32 (Tensor Float 32)
**Definition**: 32-bit Tensor Format (19-bit fraction, 8-bit exponent).
**Performance**: Faster than FP32, more accurate than FP16
**Use**: Deep learning sweet spot
**Hardware**: Ampere and newer
**Automatic**: Can be enabled via CUDA environment
**See also**: FP32, FP16, Mixed precision

### BF16 (Brain Float 16)
**Definition**: 16-bit format with FP32's exponent range.
**Advantage**: Better numerical range than FP16
**Precision**: Lower than FP32 (7-8 bits)
**Hardware**: Ada and Hopper GPUs
**Use**: Large model training
**Benefit**: Easier to use than FP16 for training
**See also**: FP16, Mixed precision

### INT8 (8-bit Integer)
**Definition**: 8-bit integer values (-128 to 127).
**Use**: Quantized inference
**Performance**: 4-8x faster than FP32
**Accuracy**: Usually small impact with proper quantization
**Tools**: PyTorch, TensorFlow quantization
**See also**: Quantization, Inference

### Mixed Precision
**Definition**: Using different precisions for different parts of computation.
**Strategy**: FP16 for compute, FP32 for accumulation
**Benefit**: 2-4x speedup with minimal accuracy loss
**Implementation**: `__half` for input, `float` for accumulation
**Frameworks**: PyTorch AMP, TensorFlow mixed precision
**See also**: FP32, FP16, Loss scaling

---

## Common Errors and Solutions

### Out of Memory (OOM)
**Error**: "cudaMalloc failed: out of memory"
**Cause**: Trying to allocate more GPU memory than available
**Solution**:
  - Reduce batch size
  - Use smaller data type (FP16 instead of FP32)
  - Free unused tensors
  - Use gradient checkpointing
**Check**: `nvidia-smi` to see memory usage
**See also**: Memory management, Batch size

### Kernel Timeout
**Error**: "Kernel failed: unspecified launch failure"
**Cause**: Kernel took too long (usually >5 seconds)
**Solution**:
  - Reduce problem size
  - Optimize kernel (use shared memory, better coalescing)
  - Check for infinite loops
**Prevention**: Profile first, optimize second
**See also**: Performance optimization, Profiling

### Warp Divergence
**Error**: Not actually an error, but performance problem
**Symptom**: Kernel runs but is slow
**Cause**: Different threads in warp taking different paths
**Solution**: Reorganize conditionals to be warp-aligned
**Detection**: Use Nsight Compute to check
**See also**: Divergence avoidance, Branch

### Race Condition
**Error**: Results inconsistent or incorrect
**Cause**: Multiple threads accessing same memory without synchronization
**Solution**:
  - Use atomic operations
  - Use shared memory with `__syncthreads()`
  - Reorganize algorithm to avoid conflicts
**See also**: Synchronization, Atomic operations

---

## Important Functions Reference

### Memory Management
- `cudaMalloc(ptr, bytes)` – Allocate GPU memory
- `cudaFree(ptr)` – Free GPU memory
- `cudaMemcpy(dst, src, bytes, direction)` – Transfer data
- `cudaMemset(ptr, value, bytes)` – Fill with value
- `cudaMallocManaged(ptr, bytes)` – Unified memory

### Synchronization
- `cudaDeviceSynchronize()` – Wait for all kernels to finish
- `__syncthreads()` – Block-level barrier
- `__syncwarp()` – Warp-level barrier

### Device Info
- `cudaGetDevice(ptr)` – Get current device
- `cudaSetDevice(id)` – Set current device
- `cudaGetDeviceProperties(props, id)` – Get GPU specs
- `cudaGetLastError()` – Get last error

### Error Handling
- `cudaError_t` – Error type
- `cudaGetErrorString(err)` – Convert error to string
- Always check return values!

---

**This glossary covers ~100 essential CUDA and GPU programming terms. Bookmark this for quick reference!**
