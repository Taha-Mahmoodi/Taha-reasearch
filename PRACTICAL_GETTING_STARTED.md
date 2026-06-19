# Practical Getting Started Guide
## CUDA and Kernel Engineering Setup & First Programs

---

## Part 1: Environment Setup

### Step 1: Install NVIDIA CUDA Toolkit

#### Windows
1. Download from: https://developer.nvidia.com/cuda-downloads
2. Run installer (choose full installation)
3. Add to PATH: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin`

#### Linux (Ubuntu/Debian)
```bash
# For Ubuntu 22.04 with CUDA 12.x
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-ubuntu2204.pin
sudo mv cuda-ubuntu2204.pin /etc/apt/preferences.d/cuda-repository-pin-600
sudo apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/3bf863cc.pub
sudo add-apt-repository "deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/ /"
sudo apt-get update
sudo apt-get -y install cuda
```

#### macOS
- Not recommended (NVIDIA dropped GPU support for macOS)
- Use cloud GPU instead

### Step 2: Install cuDNN

1. Create NVIDIA Developer account
2. Download cuDNN from: https://developer.nvidia.com/cudnn
3. Extract and add to system paths

### Step 3: Verify Installation

```bash
nvidia-smi              # Check GPU detected
nvcc --version          # Check CUDA compiler
```

Output should show your GPU and CUDA version.

### Step 4: Set Up Development Environment

#### Option A: Visual Studio Code (Recommended for beginners)

1. Install extensions:
   - C/C++ (Microsoft)
   - CUDA/C++ Syntax Highlighting

2. Create `.vscode/settings.json`:
```json
{
    "C_Cpp.default.compilerPath": "/usr/bin/gcc",
    "C_Cpp.intelliSenseEngine": "Tag Parser",
    "files.associations": {
        "*.cu": "cuda-cpp"
    }
}
```

#### Option B: Visual Studio 2022 (Windows)

1. Install with CUDA development tools
2. Create CUDA project from template
3. Build and run

#### Option C: Command Line (Most Control)

1. Use `nvcc` compiler directly
2. Create Makefile for builds

### Step 5: Compile Your First Program

```bash
# Simple compilation
nvcc my_program.cu -o my_program

# With debugging
nvcc -g -G my_program.cu -o my_program

# With optimization
nvcc -O3 my_program.cu -o my_program
```

---

## Part 2: Your First CUDA Programs

### Program 1: Hello CUDA (1 thread)

**File: `hello_cuda.cu`**

```cuda
#include <stdio.h>

// Simple kernel that runs on GPU
__global__ void helloKernel() {
    printf("Hello from block %d thread %d\n", blockIdx.x, threadIdx.x);
}

int main() {
    // Launch kernel with 1 block and 1 thread
    helloKernel<<<1, 1>>>();
    
    // Wait for GPU to finish
    cudaDeviceSynchronize();
    
    printf("Done!\n");
    return 0;
}
```

**Compile and Run:**
```bash
nvcc hello_cuda.cu -o hello_cuda
./hello_cuda
```

**Output:**
```
Hello from block 0 thread 0
Done!
```

---

### Program 2: Vector Addition (Basic Parallel)

**File: `vector_add.cu`**

```cuda
#include <stdio.h>
#include <cuda_runtime.h>

#define N 1000000  // 1 million elements

// Kernel: add two vectors
__global__ void vectorAdd(float *a, float *b, float *c, int n) {
    // Calculate global thread index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Each thread adds one pair of elements
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

int main() {
    // Allocate host memory
    float *h_a = (float*)malloc(N * sizeof(float));
    float *h_b = (float*)malloc(N * sizeof(float));
    float *h_c = (float*)malloc(N * sizeof(float));
    
    // Initialize input vectors
    for (int i = 0; i < N; i++) {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }
    
    // Allocate device memory
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, N * sizeof(float));
    cudaMalloc(&d_b, N * sizeof(float));
    cudaMalloc(&d_c, N * sizeof(float));
    
    // Copy input to device
    cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice);
    
    // Launch kernel
    // Use 256 threads per block
    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;
    vectorAdd<<<numBlocks, blockSize>>>(d_a, d_b, d_c, N);
    
    // Copy result back to host
    cudaMemcpy(h_c, d_c, N * sizeof(float), cudaMemcpyDeviceToHost);
    
    // Verify result
    bool correct = true;
    for (int i = 0; i < 10; i++) {
        if (h_c[i] != 3.0f) {
            correct = false;
            break;
        }
    }
    printf("Result: %s\n", correct ? "CORRECT" : "WRONG");
    
    // Free device memory
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    
    // Free host memory
    free(h_a);
    free(h_b);
    free(h_c);
    
    return 0;
}
```

**Compile and Run:**
```bash
nvcc vector_add.cu -o vector_add
./vector_add
```

---

### Program 3: Matrix Multiplication

**File: `matrix_mul.cu`**

```cuda
#include <stdio.h>
#include <cuda_runtime.h>

#define MATRIX_SIZE 512

// Kernel: simple matrix multiplication
__global__ void matMulKernel(float *a, float *b, float *c, int n) {
    // Get row and column indices
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < n && col < n) {
        float sum = 0.0f;
        
        // Compute dot product of row and column
        for (int k = 0; k < n; k++) {
            sum += a[row * n + k] * b[k * n + col];
        }
        
        c[row * n + col] = sum;
    }
}

int main() {
    int n = MATRIX_SIZE;
    size_t bytes = n * n * sizeof(float);
    
    // Allocate host memory
    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);
    
    // Initialize matrices
    for (int i = 0; i < n * n; i++) {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }
    
    // Allocate device memory
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);
    
    // Copy data to device
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);
    
    // Setup grid and block dimensions
    dim3 blockDim(16, 16);  // 16x16 = 256 threads per block
    dim3 gridDim((n + blockDim.x - 1) / blockDim.x,
                 (n + blockDim.y - 1) / blockDim.y);
    
    // Record time
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    
    // Launch kernel
    matMulKernel<<<gridDim, blockDim>>>(d_a, d_b, d_c, n);
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    // Copy result back
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);
    
    // Print result
    printf("Matrix size: %dx%d\n", n, n);
    printf("Time: %.2f ms\n", milliseconds);
    printf("GFLOPS: %.2f\n", (2.0f * n * n * n) / (milliseconds * 1e6));
    
    // Verify (check first few values)
    float expected = 2.0f * n;  // Each element should be n * (1.0 * 2.0)
    printf("h_c[0][0] = %.2f (expected %.2f)\n", h_c[0], expected);
    
    // Cleanup
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
    
    return 0;
}
```

**Compile and Run:**
```bash
nvcc matrix_mul.cu -o matrix_mul
./matrix_mul
```

---

## Part 3: Common Patterns

### Error Checking Pattern

```cuda
#include <stdio.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            printf("CUDA error: %s\n", cudaGetErrorString(err)); \
            exit(1); \
        } \
    } while(0)

// Usage:
CUDA_CHECK(cudaMalloc(&d_data, size));
CUDA_CHECK(cudaMemcpy(d_data, h_data, size, cudaMemcpyHostToDevice));
```

### Memory Allocation Helper

```cuda
template<typename T>
class GPU_Array {
public:
    T* d_data;
    size_t size;
    
    GPU_Array(size_t n) : size(n) {
        CUDA_CHECK(cudaMalloc(&d_data, n * sizeof(T)));
    }
    
    void copyFrom(T* h_data) {
        CUDA_CHECK(cudaMemcpy(d_data, h_data, size * sizeof(T), 
                             cudaMemcpyHostToDevice));
    }
    
    void copyTo(T* h_data) {
        CUDA_CHECK(cudaMemcpy(h_data, d_data, size * sizeof(T),
                             cudaMemcpyDeviceToHost));
    }
    
    ~GPU_Array() {
        CUDA_CHECK(cudaFree(d_data));
    }
};
```

### Simple Performance Timer

```cuda
class Timer {
private:
    cudaEvent_t start, stop;
    
public:
    Timer() {
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
    }
    
    void begin() {
        cudaEventRecord(start);
    }
    
    float end() {
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        return ms;
    }
    
    ~Timer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
};
```

---

## Part 4: Debugging

### Enable Debug Output in Kernel

```cuda
__global__ void debugKernel(int *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (threadIdx.x == 0) {  // Print from first thread only
        printf("Block %d, Thread 0: Processing element %d\n", blockIdx.x, idx);
    }
    
    if (idx < n) {
        data[idx] = idx * idx;
    }
}
```

### GPU Debugger (cuda-gdb)

```bash
# Compile with debug symbols
nvcc -g -G program.cu -o program

# Run under debugger
cuda-gdb ./program
```

### Using Nsight Visual Studio Code Extension

1. Install "Nsight Visual Studio Code Edition"
2. Create `.vscode/launch.json`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "CUDA Debug",
            "type": "cppdbg",
            "request": "launch",
            "program": "${workspaceFolder}/my_program",
            "args": [],
            "cwd": "${workspaceFolder}"
        }
    ]
}
```

---

## Part 5: Next Steps

### After Completing Programs 1-3:

1. **Modify and Experiment**
   - Change block/thread dimensions
   - Try different data sizes
   - Measure performance

2. **Add Error Checking**
   - Wrap all CUDA calls with CUDA_CHECK macro
   - Handle edge cases

3. **Optimize Matrix Multiplication**
   - Use shared memory
   - Experiment with block sizes
   - Profile with nvidia-smi

4. **Read CUDA Documentation**
   - Device Query API
   - Memory Management
   - Stream APIs

### Project 1: Image Processing
Implement grayscale conversion and blur filters.

### Project 2: Parallel Reduction
Implement sum, min, max reductions efficiently.

### Project 3: Custom Convolution
Implement 2D convolution for image filtering.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "CUDA error: invalid device" | Check `nvidia-smi`, may need to install NVIDIA drivers |
| Kernel timeout | Increase time limit or reduce computation |
| Out of memory | Reduce problem size or free unused memory |
| Wrong results | Check array indexing and data type |
| Slow execution | Check occupancy, use shared memory, profile |

---

## Quick Reference

### Common Macro Definitions

```cuda
#define THREADS_PER_BLOCK 256
#define BLOCKS(n) ((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK)

// Launch kernel
myKernel<<<BLOCKS(n), THREADS_PER_BLOCK>>>(d_data, n);
```

### Useful Functions

```cuda
// Get device properties
cudaDeviceProp prop;
cudaGetDeviceProperties(&prop, 0);
printf("GPU: %s\n", prop.name);
printf("Max threads per block: %d\n", prop.maxThreadsPerBlock);
printf("Max block dimensions: %d x %d x %d\n", 
       prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);

// Query memory
size_t free, total;
cudaMemGetInfo(&free, &total);
printf("Free memory: %.2f GB / %.2f GB\n", free / 1e9, total / 1e9);
```

---

**Ready to code? Start with Program 1, then move to Program 2!**
