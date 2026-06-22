# CUDA Troubleshooting Guide
## Solutions to Common Problems

---

## Installation Issues

### Problem: NVIDIA drivers not detected

**Symptoms**: `nvidia-smi` command not found or no GPU detected

**Checklist**:
1. Is GPU physically installed? Check BIOS settings (enable GPU)
2. Is the driver installed?
   ```bash
   nvidia-smi    # Should show GPU info
   ```
3. Driver version too old?
   ```bash
   nvidia-smi    # Check driver version
   ```

**Solutions**:

#### Windows
1. Download from https://nvidia.com/Download/driverDetails.aspx
2. Find your GPU model
3. Download and run installer
4. Restart computer
5. Verify: Open Command Prompt, type `nvidia-smi`

#### Linux (Ubuntu)
```bash
# Method 1: Using apt (easiest)
sudo apt update
sudo apt install nvidia-driver-XXX    # Replace XXX with version number

# Method 2: Using .run file
# Download from nvidia.com
sudo bash NVIDIA-Linux-x86_64-XXX.run

# Verify
nvidia-smi
```

#### macOS
- NVIDIA GPUs not supported on macOS 10.13+
- Use cloud GPU instead (Google Colab, AWS, etc.)

---

### Problem: CUDA Toolkit installation fails

**Symptoms**: Installer fails or CUDA toolkit not working after install

**Checklist**:
1. Do you have admin/sudo rights?
2. Is driver installed first?
3. Enough disk space (2-3 GB)?
4. CUDA version compatible with your driver?

**Solution**:
1. Uninstall existing CUDA (if any)
2. Install latest NVIDIA drivers first
3. Then install CUDA Toolkit
4. Install cuDNN separately
5. Add to PATH (Windows) or LD_LIBRARY_PATH (Linux)

**Verification**:
```bash
nvcc --version        # Should show CUDA version
which nvcc            # Should show path to nvcc
```

---

### Problem: "CUDA not found" during compilation

**Symptoms**: 
```
error: cannot find -lcuda
```

**Causes**: CUDA not in PATH or library path

**Linux Solution**:
```bash
# Add to ~/.bashrc
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Apply changes
source ~/.bashrc

# Verify
echo $PATH
```

**Windows Solution**:
1. Right-click "This PC" → Properties
2. Click "Advanced system settings"
3. Click "Environment Variables"
4. Add to PATH: `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin`
5. Restart terminal

---

## Compilation Issues

### Problem: "Unable to find cuBLAS at ..."

**Symptoms**: During CUDA compilation, cuBLAS not found

**Causes**: 
- cuDNN not installed
- Wrong path in compilation command

**Solution**:
1. Download cuDNN from https://developer.nvidia.com/cudnn
2. Extract to CUDA directory:
   ```bash
   # Linux
   tar -xf cudnn-linux-*.tgz
   sudo cp cudnn-*/include/cudnn.h /usr/local/cuda/include/
   sudo cp cudnn-*/lib/libcudnn* /usr/local/cuda/lib64/
   
   # Windows
   # Copy to C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\
   ```
3. Recompile

---

### Problem: Compiler can't find header files

**Symptoms**:
```
fatal error: cuda.h: No such file or directory
```

**Causes**: Header path not in include path

**Solution** (for Makefile):
```makefile
CUDA_PATH = /usr/local/cuda
INCLUDES = -I$(CUDA_PATH)/include
LIBS = -L$(CUDA_PATH)/lib64 -lcuda -lcudart
```

---

### Problem: "Unsupported GPU architecture"

**Symptoms**:
```
error: no viable overload for call to 'operator<<'
error: instantiation of undefined template 'std::vector<T, A>'
```

**Causes**: GPU architecture not specified correctly

**Solution**:
```bash
# Find your GPU's compute capability
nvidia-smi -q | grep "Compute Capability"

# Compile with correct architecture
# Kepler: -arch=sm_35
# Maxwell: -arch=sm_52
# Pascal: -arch=sm_61
# Volta: -arch=sm_70
# Turing: -arch=sm_75
# Ampere: -arch=sm_80
# Ada: -arch=sm_89

nvcc -arch=sm_80 program.cu -o program
```

---

## Runtime Errors

### Problem: "CUDA error: out of memory"

**Symptoms**:
```
CUDA error: out of memory
```

**Causes**: Allocated more GPU memory than available

**Quick Checks**:
```bash
# Check available GPU memory
nvidia-smi

# In Python:
import torch
print(torch.cuda.memory_allocated())
print(torch.cuda.memory_reserved())
print(torch.cuda.get_device_properties(0).total_memory)
```

**Solutions** (in order of preference):
1. **Reduce batch size** (most common)
   ```python
   batch_size = 32  # Try 16 or 8
   ```

2. **Use smaller data type**
   ```python
   # FP32 (4 bytes) → FP16 (2 bytes)
   x = x.half()  # PyTorch
   x = tf.cast(x, tf.float16)  # TensorFlow
   ```

3. **Free unused memory**
   ```python
   # PyTorch
   torch.cuda.empty_cache()
   
   # TensorFlow
   import tensorflow as tf
   tf.config.experimental.reset_memory_stats('GPU:0')
   ```

4. **Use gradient checkpointing** (if training)
   ```python
   # Save intermediate activations in checkpoints
   # Reduces memory by ~50% at cost of compute
   ```

5. **Upgrade GPU** (last resort)
   - RTX 4060: 8GB (~$250)
   - RTX 4070: 12GB (~$600)
   - A100: 80GB (expensive)

---

### Problem: "Kernel failed: unspecified launch failure"

**Symptoms**:
```
Kernel failed: unspecified launch failure
```

**Possible Causes**:
1. **Kernel timeout** (most likely)
2. **Array out of bounds**
3. **Infinite loop**
4. **Invalid memory access**

**Solutions**:

1. **Check for timeouts**
   - GPU driver has 5-second timeout for each kernel
   - Try reducing problem size
   - Optimize kernel to run faster

2. **Add bounds checking**:
   ```cuda
   __global__ void myKernel(float *data, int n) {
       int idx = blockIdx.x * blockDim.x + threadIdx.x;
       
       // ALWAYS check bounds
       if (idx < n) {
           // Use data[idx]
       }
   }
   ```

3. **Check for infinite loops**:
   ```cuda
   // BAD - could be infinite
   for (int i = 0; i < num; i++) {
       if (some_condition) break;  // Must eventually break
   }
   ```

4. **Test with smaller input**:
   ```bash
   # Try with much smaller data
   ./program 1000  # Instead of 1000000
   ```

---

### Problem: Results are wrong/different each time

**Symptoms**:
- Program runs but output is inconsistent
- Different results on different runs
- Race conditions suspected

**Causes**: Unprotected memory access from multiple threads

**Solution 1: Add synchronization** (if in same block)
```cuda
__global__ void myKernel(int *result) {
    // Each thread computes partial sum
    int partial = threadIdx.x * 10;
    
    // Sync before reading others' work
    __syncthreads();
    
    // Now safe to read
    if (threadIdx.x == 0) {
        result[0] = partial * blockDim.x;
    }
}
```

**Solution 2: Use atomic operations**
```cuda
__global__ void myKernel(int *counter) {
    // Safe from race condition
    atomicAdd(counter, 1);
}
```

**Solution 3: Redesign algorithm**
```cuda
// Instead of everyone updating same memory:
// Each thread has its own memory, combine at end
__global__ void myKernel(int *global_sum) {
    int local_sum = threadIdx.x;  // Thread's own memory
    
    __syncthreads();  // Everyone computed
    
    // One thread combines
    if (threadIdx.x == 0) {
        for (int i = 0; i < blockDim.x; i++) {
            // Combine results
        }
    }
}
```

---

### Problem: Kernel timeout

**Symptoms**:
- Kernel takes >5 seconds
- Program hangs or crashes
- "Timeout" in error

**Reasons**:
- Computation too heavy for single kernel invocation
- Inefficient algorithm

**Solutions**:

1. **Optimize algorithm** (first choice)
   - Better memory access pattern
   - Use shared memory
   - Fuse kernels

2. **Increase timeout** (Windows only)
   ```
   # Edit Registry:
   HKEY_LOCAL_MACHINE\SYSTEM\CurrentControlSet\
   Control\GraphicsDrivers\Scheduler\EnablePreemption
   Change value: 0
   
   # Or via command line:
   set CUDA_DEVICE_ORDER=PCI_BUS_ID
   set CUDA_VISIBLE_DEVICES=0
   ```

3. **Split computation**
   ```cuda
   // Process in chunks instead of one huge kernel
   for (int chunk = 0; chunk < num_chunks; chunk++) {
       myKernel<<<grid, block>>>(data + chunk * size, ...);
       cudaDeviceSynchronize();
   }
   ```

---

## Performance Issues

### Problem: Kernel is very slow (10x slower than expected)

**Symptoms**: Kernel runs but takes much longer than expected

**Diagnostic**:
```bash
# Profile with Nsight Compute
ncu ./program

# Look for:
# - Low occupancy
# - Low memory bandwidth utilization
# - Bank conflicts
# - Cache misses
```

**Solutions** (check in order):

1. **Memory bandwidth bottleneck?**
   - Check Nsight: "Memory Workload Analysis"
   - If DRAM bandwidth ~90%: Use shared memory or fusion

2. **Not utilizing GPU?**
   - Check Nsight: "SM Activity"
   - If <50%: Increase block size or grid size

3. **Register pressure?**
   - Check Nsight: "Registers Per Thread"
   - If high: Reduce complexity per thread

4. **Bank conflicts?**
   - Check Nsight: "Shared Memory Bank Conflicts"
   - Solution: Pad arrays or change access pattern

5. **Warp divergence?**
   - Check Nsight: "SM Efficiency"
   - Solution: Align branching to warp boundaries

---

### Problem: GPU utilization is low (<50%)

**Symptoms**: GPU not being fully used, CPU might be faster

**Diagnosis**:
```bash
# Check with nvidia-smi
watch -n 0.5 nvidia-smi -q | grep "Gpu Utilization"

# Profile with Nsight
ncu ./program
# Look at "SM Activity"
```

**Common Causes & Solutions**:

1. **Too few threads**
   ```cuda
   // Bad: Too few blocks
   myKernel<<<1, 64>>>(data);    // Only 64 threads total
   
   // Good: Thousands of threads
   int blocks = (n + 255) / 256;
   myKernel<<<blocks, 256>>>(data);
   ```

2. **Waiting for CPU** (PCIe bottleneck)
   - Solution: Batch more computations before transfer
   - Move more of pipeline to GPU

3. **Synchronization points**
   - Too many `cudaDeviceSynchronize()` calls
   - Use streams for async execution

---

## Debugging Tips

### Technique 1: Printf in Kernels
```cuda
__global__ void debugKernel(int *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx == 0) {  // Only print from one thread to avoid spam
        printf("Processing %d elements\n", n);
    }
    
    if (idx < n && data[idx] < 0) {
        printf("Found negative at index %d: %d\n", idx, data[idx]);
    }
}
```

**Caution**: Printf is slow, use sparingly

### Technique 2: Copy result to CPU for inspection
```cuda
// In kernel
if (idx == 0) {
    result[0] = computed_value;
}

// Then in host:
cudaMemcpy(&h_result, d_result, sizeof(float), cudaMemcpyDeviceToHost);
printf("Result: %f\n", h_result);
```

### Technique 3: Smaller test case
```cuda
// Instead of testing with 1 million elements
// Test with 32 elements and print everything

myKernel<<<1, 32>>>(data, 32);  // 1 block, 32 threads

// Easy to debug, can verify by hand
```

### Technique 4: Comparison with CPU version
```c
// Host (CPU) version for comparison
void add_cpu(float *a, float *b, float *c, int n) {
    for (int i = 0; i < n; i++) {
        c[i] = a[i] + b[i];
    }
}

// Main
add_cpu(h_a, h_b, h_c_cpu, n);
add_gpu(d_a, d_b, d_c_gpu, n);

// Compare results
bool correct = true;
for (int i = 0; i < n; i++) {
    if (fabs(h_c_cpu[i] - h_c_gpu[i]) > 1e-5) {
        printf("Mismatch at %d: CPU=%f, GPU=%f\n", i, h_c_cpu[i], h_c_gpu[i]);
        correct = false;
    }
}
```

### Technique 5: Use cuda-gdb
```bash
# Compile with debug symbols
nvcc -g -G program.cu -o program

# Run in debugger
cuda-gdb ./program

# Common commands:
# break <kernel name>
# run <args>
# step  (into kernel)
# next  (over kernel)
# print variable
# backtrace
# continue
```

---

## Environment Issues

### Problem: CUDA visible but slow

**Symptoms**: CUDA detected but runs slowly

**Causes**: Integrated vs discrete GPU

**Check which GPU is being used**:
```bash
# Linux
nvidia-smi -q | grep "Bus ID"

# In program:
cudaGetDevice(&device);
cudaDeviceProp props;
cudaGetDeviceProperties(&props, device);
printf("Using GPU: %s\n", props.name);
```

**Force discrete GPU**:
```bash
# If system has multiple GPUs
export CUDA_VISIBLE_DEVICES=1  # Use GPU 1 instead
```

---

### Problem: "Illegal Instruction" or segfault

**Symptoms**: Program crashes with segmentation fault

**Causes**: 
1. Incorrect GPU architecture specified
2. Memory corruption
3. Array access out of bounds in kernel

**Solutions**:
1. Verify GPU architecture:
   ```bash
   nvidia-smi -q | grep "Compute Capability"
   ```

2. Add bounds checks everywhere:
   ```cuda
   if (idx < n) {
       // Safe access
   }
   ```

3. Use cuda-gdb to find exact line

---

## Quick Reference Table

| Problem | Quick Check | Quick Fix |
|---------|-----------|----------|
| GPU not detected | `nvidia-smi` | Update driver |
| Out of memory | `nvidia-smi` | Reduce batch size |
| Wrong output | Add printf | Check bounds |
| Slow kernel | `ncu ./program` | Use shared memory |
| Timeout | Check computation | Split into chunks |
| Compil error | Read error message | Add CUDA_PATH |

---

## Getting Help

### Before posting for help, check:
1. [ ] Ran `nvidia-smi` (GPU detected?)
2. [ ] Checked `nvcc --version` (CUDA installed?)
3. [ ] Read error message (what line?)
4. [ ] Searched Stack Overflow
5. [ ] Tried with smaller problem size
6. [ ] Tried with CPU version first
7. [ ] Added error checking

### Where to ask:
- **Official**: NVIDIA Forums (forums.developer.nvidia.com)
- **Quick answer**: Stack Overflow (tag: cuda)
- **Friendly**: Reddit r/cuda
- **Community**: NVIDIA GTC forums

### What to include:
1. Your GPU: `nvidia-smi` output
2. Error message (full, not summary)
3. Minimal code that reproduces issue
4. What you tried already
5. Expected vs actual behavior

---

## Prevention: Best Practices

✓ Always check return codes:
```cuda
cudaError_t err = cudaMalloc(&ptr, size);
if (err != cudaSuccess) {
    printf("CUDA error: %s\n", cudaGetErrorString(err));
}
```

✓ Add bounds checking:
```cuda
if (idx < n) { /* use data */ }
```

✓ Test with small inputs first:
```bash
./program 1024  # Before trying 1000000
```

✓ Compare with CPU version:
```cpp
// Verify kernel against CPU implementation
```

✓ Profile before optimizing:
```bash
ncu ./program  # Before trying to speed up
```

---

**When all else fails**: Reduce problem size by 10x and try again!

---

**Last Updated**: June 2026
**Common issues covered**: 20+
**Solutions provided**: 50+
