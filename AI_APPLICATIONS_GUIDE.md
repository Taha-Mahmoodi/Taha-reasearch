# CUDA and Kernel Engineering in AI
## Practical Applications and Deep Dives

---

## Table of Contents
1. [How AI Models Use GPUs](#how-ai-models-use-gpus)
2. [Key Operations in Deep Learning](#key-operations-in-deep-learning)
3. [From Algorithm to GPU Kernel](#from-algorithm-to-gpu-kernel)
4. [Real-World Examples](#real-world-examples)
5. [Optimization Techniques](#optimization-techniques)
6. [Modern Framework Internals](#modern-framework-internals)

---

## How AI Models Use GPUs

### The AI Computation Pipeline

```
Model Code (Python)
         ↓
Framework (PyTorch/TensorFlow)
         ↓
High-level Operations (matmul, conv2d)
         ↓
cuBLAS/cuDNN Libraries
         ↓
Custom CUDA Kernels
         ↓
GPU Hardware Execution
         ↓
Result Back to CPU
```

### Why Every Part Matters

Even if you use PyTorch (high-level), understanding each layer means:
- **Debugging** when models are slow
- **Optimization** when production needs faster inference
- **Custom models** for unique architectures
- **Research** on novel algorithms

### Performance Impact Numbers

```
Operation          CPU Time    GPU Time    Speedup
Matrix 10kx10k     2.5s        0.05s       50x
Conv2D (ResNet)    4.2s        0.08s       52x
Transformer Attn   5.8s        0.15s       39x
Data Transfer      2.0s        0.2s        10x
```

---

## Key Operations in Deep Learning

### 1. Matrix Multiplication (GEMM)

Most critical operation in AI - used in:
- Dense layers (FC)
- Convolution operations (img2col)
- Attention mechanisms

**Mathematical Operation:**
```
C[i,j] = Σ(A[i,k] * B[k,j])
        k=0 to K
```

**GPU Implementation Approach:**
1. **Simple version**: 1 thread per output element
2. **Coalesced version**: Optimize memory access patterns
3. **Tiled version**: Use shared memory
4. **Optimized**: Hand-tuned for specific hardware

**Performance:**
- Peak GPU throughput: ~10-300 TFLOPS (depending on GPU)
- Good implementation: 80-90% of peak
- Naive implementation: 5-10% of peak

**Code Skeleton:**
```cuda
__global__ void matmul_tiled(float *A, float *B, float *C, 
                             int M, int N, int K) {
    // Load tiles into shared memory
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];
    
    float accum = 0.0f;
    
    // Process multiple tiles
    for (int tile = 0; tile < (K + TILE_SIZE - 1) / TILE_SIZE; tile++) {
        // Load tile from global to shared memory
        // Synchronize
        // Compute partial result
        // Synchronize
    }
    
    // Store result
}
```

### 2. Convolution Operations

Used in:
- CNNs (ResNet, VGG, etc.)
- Image processing
- Feature extraction

**What a Convolution Does:**
```
Output[y,x] = Σ Σ Input[y+dy, x+dx] * Kernel[dy, dx]
            dy dx
```

**GPU Implementation Strategies:**

#### Strategy A: Naive Per-Output-Element
```cuda
__global__ void conv2d_naive(float *input, float *kernel, float *output,
                            int H, int W, int K) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (x < W && y < H) {
        float sum = 0.0f;
        for (int ky = 0; ky < K; ky++) {
            for (int kx = 0; kx < K; kx++) {
                sum += input[y+ky][x+kx] * kernel[ky][kx];
            }
        }
        output[y][x] = sum;
    }
}
```

#### Strategy B: Shared Memory Optimization
```cuda
__global__ void conv2d_shared(float *input, float *kernel, float *output,
                             int H, int W, int K) {
    // Preload input patch to shared memory
    __shared__ float tile[TILE_SIZE + K - 1][TILE_SIZE + K - 1];
    
    // Cooperatively load tile
    // Synchronize
    // Compute output in tile
    // Store result
}
```

### 3. Attention Mechanism (Transformer)

**Scaled Dot-Product Attention:**
```
Attention(Q,K,V) = softmax(Q·K^T / √d_k)·V
```

**Three Key Operations:**
1. **Q·K^T**: Matrix multiply (NxN where N = sequence length)
2. **softmax**: Numerically stable softmax
3. **Result·V**: Another matrix multiply

**GPU Challenge**: 
- Memory vs computation tradeoff
- Large intermediate matrices
- Numerical stability

**Optimization: Flash Attention**
```cuda
// Instead of:
// attn = softmax(Q @ K.T) @ V  // O(N²) memory
//
// Do:
// Process in blocks, compute softmax and multiply in-place
// Result: O(N) memory, faster execution
```

### 4. Batch Normalization

**Forward Pass Formula:**
```
y = (x - mean) / sqrt(var + eps) * scale + bias
```

**GPU Challenges**:
- Need to compute mean/var across batch
- Reduction operation (expensive)
- Backward pass is complex

**Kernel Structure**:
```cuda
__global__ void batchnorm_forward(float *x, float *y, float *scale, 
                                  float *bias, float *mean, float *var) {
    // Step 1: Reduce to compute mean and variance
    // Step 2: Normalize
    // Step 3: Scale and shift
}
```

---

## From Algorithm to GPU Kernel

### Case Study: Softmax

**Mathematical Definition:**
```
softmax(x_i) = exp(x_i) / Σ exp(x_j)
```

### Version 1: Naive (Numerical Issues)

```cuda
__global__ void softmax_v1(float *input, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        float sum = 0.0f;
        // PROBLEM: exp() can overflow!
        for (int i = 0; i < n; i++) {
            sum += expf(input[i]);
        }
        output[idx] = expf(input[idx]) / sum;
    }
}
```

**Problems:**
- exp(1000) = overflow
- exp(-1000) = underflow
- Numerically unstable

### Version 2: Numerically Stable

```cuda
__global__ void softmax_v2(float *input, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < n) {
        // Step 1: Find max (prevents overflow)
        float max_val = input[0];
        for (int i = 0; i < n; i++) {
            max_val = fmaxf(max_val, input[i]);
        }
        
        // Step 2: Compute sum of exp(x - max)
        float sum = 0.0f;
        for (int i = 0; i < n; i++) {
            sum += expf(input[i] - max_val);
        }
        
        // Step 3: Compute softmax
        output[idx] = expf(input[idx] - max_val) / sum;
    }
}
```

**Why this works:**
- exp(x - max) = exp(x) / exp(max)
- If max = largest value, exp(x - max) ≤ 1
- No overflow!

### Version 3: Optimized with Reduction

```cuda
__global__ void softmax_v3(float *input, float *output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ float shared_max;
    __shared__ float shared_sum;
    
    if (idx < n) {
        // Cooperatively find max
        float max_val = input[idx];
        __syncthreads();
        
        // Parallel reduction for max
        // (simplified - real version more complex)
        atomicMax_block(&shared_max, __float_as_int(max_val));
        __syncthreads();
        
        // Parallel reduction for sum
        float exp_val = expf(input[idx] - shared_max);
        atomicAdd(&shared_sum, exp_val);
        __syncthreads();
        
        // Store result
        output[idx] = exp_val / shared_sum;
    }
}
```

---

## Real-World Examples

### Example 1: PyTorch to CUDA

**PyTorch Code:**
```python
import torch

# Create tensors
A = torch.randn(1024, 1024, device='cuda')
B = torch.randn(1024, 1024, device='cuda')

# Matrix multiply (calls optimized CUDA kernels)
C = torch.matmul(A, B)
```

**What Happens Under the Hood:**
1. PyTorch recognizes matmul operation
2. Looks up registered CUDA kernels
3. Calls cuBLAS (NVIDIA's optimized library)
4. cuBLAS kernel runs on GPU
5. Result returned to PyTorch tensor

**The Kernel (Simplified):**
```cuda
// Inside NVIDIA's cuBLAS library
__global__ void cublas_sgemm_kernel(float *A, float *B, float *C,
                                     int M, int N, int K) {
    // Highly optimized, uses:
    // - Shared memory tiling
    // - Register blocking
    // - Instruction parallelism
    // - Bank conflict avoidance
    // 1000+ lines of actual code
}
```

### Example 2: Deep Learning Inference Pipeline

**Code:**
```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
).cuda()

x = torch.randn(32, 784, device='cuda')  # 32 samples
y = model(x)  # Forward pass
```

**GPU Execution Timeline:**

```
Time    Operation           Kernel Used
0.0ms   Input prepared      (CPU → GPU transfer)
0.1ms   Linear 1 (784→128)  matmul kernel + bias add
0.2ms   ReLU                activation kernel
0.3ms   Linear 2 (128→10)   matmul kernel + bias add
0.4ms   Output ready        (GPU → CPU transfer optional)
```

**GPU Kernels Launched:**
1. Bias add kernel (add 128 values to each row)
2. ReLU kernel (max(0, x) for each element)
3. Matrix multiply kernel
4. Output bias add kernel

---

## Optimization Techniques

### 1. Kernel Fusion

**Before (Separate Kernels):**
```cuda
matmul<<<...>>>(A, B, C);  // Output → global memory
relu<<<...>>>(C, D);        // Read from global memory
```

**After (Fused Kernel):**
```cuda
__global__ void matmul_relu(float *A, float *B, float *D) {
    // Compute C[i,j]
    float c_val = 0.0f;
    for (int k = 0; k < K; k++) {
        c_val += A[...] * B[...];
    }
    
    // Immediately apply ReLU
    c_val = fmaxf(0.0f, c_val);
    
    // Store directly
    D[...] = c_val;
}
```

**Benefits:**
- Avoid global memory round trip
- Better cache utilization
- 30-50% speedup typical

### 2. Mixed Precision

**Strategy**: Use lower precision where safe

```cuda
__global__ void mixed_precision_matmul(
    __half *A,           // FP16 input
    __half *B,           // FP16 input
    float *C) {          // FP32 output (or FP16)
    
    float accum = 0.0f;  // Keep accumulation in FP32
    
    for (int k = 0; k < K; k++) {
        __half a = A[...];
        __half b = B[...];
        
        // Tensor Core instruction (FP16 × FP16 → FP32)
        accum = __hfma(a, b, accum);
    }
    
    C[...] = accum;
}
```

**Impact:**
- 2x memory bandwidth reduction
- Faster computation on Tensor Cores
- Numerical stability requires care

### 3. Asynchronous Execution

```cuda
// Overlap GPU compute with data transfer
cudaStream_t stream1, stream2;
cudaStreamCreate(&stream1);
cudaStreamCreate(&stream2);

// Transfer batch 2 while computing batch 1
cudaMemcpyAsync(d_batch2, h_batch2, size, 
                cudaMemcpyHostToDevice, stream2);
kernel<<<grid, block, 0, stream1>>>(d_batch1, ...);

cudaStreamSynchronize(stream1);  // Wait for batch 1
cudaStreamSynchronize(stream2);  // Wait for batch 2 transfer

// Process batch 2 while transferring batch 3
```

**Benefit**: Hide PCIe latency

---

## Modern Framework Internals

### How PyTorch Implements Operations

**File Structure:**
```
pytorch/
├── aten/
│   └── src/ATen/native/cuda/
│       ├── Activation.cu    # ReLU, Sigmoid, Tanh kernels
│       ├── MatMul.cu        # Matrix multiply kernels
│       ├── Normalization.cu # BatchNorm, LayerNorm
│       └── ...
└── torch/nn/
    └── modules/
        ├── activation.py    # Python wrapper
        └── ...
```

**Execution Flow:**

```python
x = torch.relu(x)
         ↓
(torch/nn/functional.py)
torch.relu() → at::relu()
         ↓
(aten/src/ATen/native/cuda/Activation.cu)
__global__ void relu_kernel(float *input, float *output) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    output[idx] = fmaxf(0.0f, input[idx]);
}
```

### TensorFlow Backend

**Similar structure but called XLA (Compiler):**

```
TensorFlow Operation
    ↓
XLA Compiler
    ↓
LLVM IR
    ↓
NVIDIA NVPTX
    ↓
GPU Binary
    ↓
Execution
```

---

## Learning Path for AI Applications

### Phase 1: Understand Operations (2-3 weeks)
- [ ] Read "What is this operation?"
- [ ] Find it in PyTorch source
- [ ] Implement naive version
- [ ] Profile vs PyTorch

### Phase 2: Optimize (2-3 weeks)
- [ ] Identify bottleneck
- [ ] Apply optimization technique
- [ ] Measure improvement
- [ ] Compare to library

### Phase 3: Implement Modern Architecture (4 weeks)
Choose one:
- [ ] Vision: Convolution optimization
- [ ] NLP: Attention implementation
- [ ] LLM: Custom operator (token generation)

### Phase 4: Production (4+ weeks)
- [ ] Support multiple data types (FP32, FP16, INT8)
- [ ] Support multiple batch sizes
- [ ] Write comprehensive benchmarks
- [ ] Document for team

---

## Specific Projects

### Project: Optimized ReLU

**Start:**
```cuda
// Naive (wrong!)
__global__ void relu_bad(float *x, int n) {
    int i = threadIdx.x;
    x[i] = max(0, x[i]);  // Only processes blockDim.x elements
}
```

**Better:**
```cuda
__global__ void relu_good(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = fmaxf(0.0f, x[i]);
    }
}
```

**Optimized:**
```cuda
__global__ void relu_optimized(float *x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Process 4 elements per thread (increase work per thread)
    for (int j = 0; j < 4; j++) {
        int idx = i + j * gridDim.x * blockDim.x;
        if (idx < n) {
            x[idx] = fmaxf(0.0f, x[idx]);
        }
    }
}
```

### Project: Custom Attention

```cuda
// Simplified attention kernel
__global__ void attention_fused(
    float *Q, float *K, float *V,  // Input
    float *output,                  // Output
    int seq_len, int d_model) {
    
    int query_pos = blockIdx.x;
    int head = blockIdx.y;
    int thread_id = threadIdx.x;
    
    // 1. Compute Q @ K^T (produce attention scores)
    float score = 0.0f;
    for (int k_pos = 0; k_pos < seq_len; k_pos++) {
        score += Q[query_pos * d_model + thread_id] *
                K[k_pos * d_model + thread_id];
    }
    
    // 2. Apply softmax (simplified)
    score = exp(score / sqrtf((float)d_model));
    
    // 3. Multiply by V (weighted sum)
    float result = 0.0f;
    for (int k_pos = 0; k_pos < seq_len; k_pos++) {
        result += score * V[k_pos * d_model + thread_id];
    }
    
    output[query_pos * d_model + thread_id] = result;
}
```

---

## Resources for AI Applications

### Official Documentation
- PyTorch CUDA semantics: pytorch.org/docs/stable/cuda.html
- TensorFlow GPU support: tensorflow.org/guide/gpu
- NVIDIA cuDNN: docs.nvidia.com/deeplearning/cudnn

### Research Papers
- "GEMM: From Pure Math to High Performance" - technical deep dives
- "FlashAttention" - optimization of attention mechanism
- "Megatron-LM" - distributed transformer training

### Open Source References
- PyTorch: github.com/pytorch/pytorch (see aten/src/ATen/native/cuda/)
- Flash Attention: github.com/HazyResearch/flash-attention
- NVIDIA Samples: github.com/nvidia/cuda-samples

---

**Next: Pick a simple operation from your favorite framework and implement it!**
