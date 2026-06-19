# CUDA Learning Quick Reference & Progress Tracker

## Quick Reference Guide

### Essential CUDA Syntax

#### Kernel Definition
```cuda
__global__ void kernelName(int *data, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // kernel code
    }
}
```

#### Kernel Launch
```cuda
kernelName<<<numBlocks, threadsPerBlock>>>(d_data, n);
```

#### Memory Management
```cuda
cudaMalloc(&d_ptr, bytes);                    // Allocate
cudaMemcpy(dst, src, bytes, direction);       // Transfer
cudaFree(d_ptr);                              // Free
```

#### Key Variables
```cuda
blockIdx.x, blockIdx.y, blockIdx.z           // Block position in grid
blockDim.x, blockDim.y, blockDim.z           // Block dimensions
threadIdx.x, threadIdx.y, threadIdx.z        // Thread position in block
gridDim.x, gridDim.y, gridDim.z              // Grid dimensions
```

#### Memory Attributes
```cuda
__global__    // Function runs on GPU, called from CPU
__device__    // Function runs on GPU, called from GPU
__host__      // Function runs on CPU (default)
__shared__    // Shared memory (per block)
__constant__  // Constant memory
__restrict__  // No aliasing hint
```

---

## Quick Command Reference

### Compilation
```bash
# Basic compilation
nvcc program.cu -o program

# With debugging
nvcc -g -G program.cu -o program

# With optimization
nvcc -O3 program.cu -o program

# Specific GPU architecture
nvcc -arch=sm_80 program.cu -o program

# Verbose compilation
nvcc --verbose program.cu -o program
```

### Checking GPU
```bash
nvidia-smi                    # GPU status and memory
nvidia-smi -l 1              # Update every 1 second
nvidia-smi dmon              # GPU metrics
```

### Performance Profiling
```bash
ncu ./program                 # NVIDIA Nsight Compute
nsys profile ./program        # NVIDIA Nsight Systems
```

### Debugging
```bash
cuda-gdb ./program            # CUDA debugger
```

---

## Memory Calculation Quick Math

### Memory Required
```
Bytes needed = Number of elements × Size per element

Examples:
1 million floats = 1,000,000 × 4 bytes = 4 MB
Matrix 10000×10000 FP32 = 100M × 4B = 400 MB
Batch 128 images 224×224×3 = 128 × 224 × 224 × 3 × 4 = 600 MB
```

### Block/Grid Calculation
```
Threads needed = Problem size
Block size = Commonly 256
Number of blocks = (Problem size + Block size - 1) / Block size

Example:
Process 1 million elements
Block size = 256
Blocks needed = (1,000,000 + 256 - 1) / 256 = 3907
```

### Bandwidth Calculation
```
Bandwidth = (Data transferred in bytes) / (Time in seconds)

Example:
Transfer 400 MB in 5 ms
Bandwidth = 400 MB / 0.005 s = 80,000 MB/s = 80 GB/s
```

---

## Optimization Checklist

When kernel is too slow:

- [ ] Check if problem is bound by memory (not compute)
  - Use `nvidia-smi` to check GPU utilization
  - Use Nsight to check memory bandwidth usage
  
- [ ] If memory bound:
  - [ ] Check memory coalescing (are threads accessing sequential memory?)
  - [ ] Use shared memory to reduce global memory accesses
  - [ ] Reduce data transfer size (compress, quantize)
  
- [ ] If compute bound:
  - [ ] Increase work per thread (reduce synchronization)
  - [ ] Use faster math operations (fast_sin vs sin)
  - [ ] Check for branch divergence (different paths per thread)
  
- [ ] General optimizations:
  - [ ] Tune block size (try 128, 256, 512)
  - [ ] Check occupancy (should be >50%)
  - [ ] Profile with Nsight to identify bottleneck
  - [ ] Fuse kernels (reduce global memory round trips)

---

## Learning Progress Tracker

### Foundation Phase (Weeks 1-8)

#### Week 1-2: Computer Fundamentals
- [ ] Understand binary and number systems
- [ ] Learn CPU vs GPU differences
- [ ] Understand memory hierarchy
- [ ] Know what a thread is
- [ ] **Time invested**: ___ hours
- [ ] **Resources used**: ___________

#### Week 3-4: Python Programming
- [ ] Variables and data types
- [ ] Control flow (if/else, loops)
- [ ] Data structures (lists, dicts)
- [ ] Functions
- [ ] **Completed projects**: ___________
- [ ] **Time invested**: ___ hours

#### Week 5-6: C++ Fundamentals
- [ ] Pointers and memory addresses
- [ ] Dynamic memory (new/delete)
- [ ] Arrays and vectors
- [ ] Functions and scope
- [ ] **Completed programs**: ___________
- [ ] **Time invested**: ___ hours

#### Week 7-8: CUDA Basics
- [ ] Write first kernel
- [ ] Memory allocation/transfer
- [ ] Use blockIdx and threadIdx
- [ ] Error handling
- [ ] **Completed programs**: 
  - [ ] hello_cuda
  - [ ] vector_add
  - [ ] matrix_add
- [ ] **Time invested**: ___ hours

**Foundation Phase Completion Date**: __________

---

### Intermediate Phase (Weeks 9-16)

#### Week 9-10: Advanced C++
- [ ] Classes and inheritance
- [ ] STL containers
- [ ] Smart pointers
- [ ] **Code written**: ___________
- [ ] **Time invested**: ___ hours

#### Week 11-12: GPU Architecture
- [ ] Understand SM (Streaming Multiprocessor)
- [ ] Know warp execution model
- [ ] Understand memory hierarchy
- [ ] Bank conflicts and coalescing
- [ ] **Resources studied**: ___________
- [ ] **Time invested**: ___ hours

#### Week 13-14: CUDA Optimization
- [ ] Memory coalescing
- [ ] Shared memory usage
- [ ] Avoid bank conflicts
- [ ] Profile with Nsight
- [ ] **Optimized programs**:
  - [ ] Optimized matrix multiplication
  - [ ] Fast reduction
  - [ ] Image processing kernel
- [ ] **Time invested**: ___ hours

#### Week 15-16: Deep Learning Kernels
- [ ] Understand convolution
- [ ] Implement activation kernel
- [ ] Learn about cuDNN
- [ ] Study attention mechanism
- [ ] **Completed projects**:
  - [ ] Conv kernel
  - [ ] ReLU kernel
  - [ ] Custom layer kernel
- [ ] **Time invested**: ___ hours

**Intermediate Phase Completion Date**: __________

---

### Advanced Phase (Weeks 17-24)

#### Week 17-18: Advanced Optimization
- [ ] Tensor cores
- [ ] Mixed precision
- [ ] Kernel fusion
- [ ] Asynchronous operations
- [ ] **Optimizations implemented**: ___________
- [ ] **Performance improvement**: ___x

#### Week 19-20: Complex Algorithms
- [ ] Prefix sum
- [ ] Merge sort
- [ ] FFT
- [ ] Matrix operations
- [ ] **Algorithms implemented**: ___________
- [ ] **Time invested**: ___ hours

#### Week 21-22: Framework Integration
- [ ] Custom PyTorch operator
- [ ] TensorFlow kernel
- [ ] Framework extension
- [ ] **Integrated projects**: ___________
- [ ] **Time invested**: ___ hours

#### Week 23-24: Capstone Project
- [ ] Project: ___________________________
- [ ] Repository: ___________________________
- [ ] Performance: ___x faster than baseline
- [ ] Documentation: Complete
- [ ] **Time invested**: ___ hours

**Advanced Phase Completion Date**: __________

---

## Specific Learning Goals

### Goal 1: First CUDA Program
**Status**: 
- [ ] Environment set up
- [ ] Code written
- [ ] Compiled successfully
- [ ] Runs correctly
- **Target date**: __________

### Goal 2: 50x Speedup vs CPU
**Status**:
- [ ] Program written
- [ ] CPU version benchmarked
- [ ] GPU version optimized
- [ ] Achieved 50x or higher
- **Current speedup**: ___x
- **Target date**: __________

### Goal 3: Contribute to OSS
**Status**:
- [ ] Project identified: ___________
- [ ] Issue found: ___________
- [ ] Pull request submitted
- [ ] PR merged
- **Target date**: __________

### Goal 4: Solve Complex Algorithm
**Status**:
- [ ] Algorithm chosen: ___________
- [ ] Paper understood
- [ ] Implementation complete
- [ ] Results verified
- **Target date**: __________

### Goal 5: Land GPU Job
**Status**:
- [ ] Resume prepared
- [ ] Portfolio complete
- [ ] Interviews scheduled
- [ ] Offer received
- **Target date**: __________

---

## Resource Tracking

### Books Completed
- [ ] Book: ___________________________
  - [ ] Chapters: ___
  - [ ] Completed: __/__/____
  
- [ ] Book: ___________________________
  - [ ] Chapters: ___
  - [ ] Completed: __/__/____

### Courses Completed
- [ ] Course: ___________________________
  - [ ] Progress: ___%
  - [ ] Completed: __/__/____
  
- [ ] Course: ___________________________
  - [ ] Progress: ___%
  - [ ] Completed: __/__/____

### Papers Read
- [ ] Paper: ___________________________
  - [ ] Key insights: ___________________
  - [ ] Read date: __/__/____
  
- [ ] Paper: ___________________________
  - [ ] Key insights: ___________________
  - [ ] Read date: __/__/____

### Projects Built
- [ ] Project: ___________________________
  - [ ] GitHub: ___________________________
  - [ ] Status: Completed / In Progress
  - [ ] Lines of code: ____
  - [ ] Completed: __/__/____

---

## Performance Benchmarks to Beat

Keep track of your improvements:

| Operation | Size | CPU Time | GPU v1 | GPU v2 | Best |
|-----------|------|----------|--------|---------|------|
| Vector Add | 1M | | | | |
| Matrix Mul | 1024² | | | | |
| Conv2D | 3×224² | | | | |
| Reduction | 1M | | | | |
| **Speedup Goal** | | baseline | | | **50x+** |

---

## Study Notes Template

Use this for each major concept:

### Concept: ___________________________

**What it is**:
___________________________________________

**Why it matters**:
___________________________________________

**How to use it**:
___________________________________________

**Common mistakes**:
___________________________________________

**Code example**:
```cuda
// Your code here
```

**Next steps**:
- [ ] ___________________________
- [ ] ___________________________

**Date learned**: __/__/____

---

## Interview Preparation Checklist

### Knowledge Questions
- [ ] Explain CUDA thread model
- [ ] What is a warp?
- [ ] GPU memory hierarchy
- [ ] When to use shared memory?
- [ ] How to optimize memory bandwidth?
- [ ] What is occupancy?
- [ ] Kernel launch configuration
- [ ] Difference between __global__ and __device__

### Technical Questions
- [ ] Implement vector addition
- [ ] Optimize matrix multiplication
- [ ] Detect memory conflicts
- [ ] Design attention kernel
- [ ] Analyze performance bottleneck
- [ ] Explain bandwidth utilization

### Projects to Showcase
1. **Project**: _______________
   - Lines of code: ___
   - Performance: ___x faster
   - GitHub link: _______________

2. **Project**: _______________
   - Lines of code: ___
   - Performance: ___x faster
   - GitHub link: _______________

3. **Project**: _______________
   - Lines of code: ___
   - Performance: ___x faster
   - GitHub link: _______________

---

## Motivation and Milestones

### Weekly Check-in Template
**Week of __/__/____**

**What I learned**:
- ___________________________
- ___________________________

**What I built**:
- ___________________________

**Challenges faced**:
- ___________________________

**Solutions found**:
- ___________________________

**Next week's goals**:
- [ ] ___________________________
- [ ] ___________________________

**Mood**: 😞 😐 😊 🤩

---

## Emergency Reference

### Kernel not running? Check:
```
1. Compilation errors? nvcc has detailed error messages
2. Memory insufficient? Check nvidia-smi
3. Wrong grid/block? Try blockDim.x = 256, gridDim.x = (n+255)/256
4. Array out of bounds? Add bounds check: if (idx < n)
5. Synchronization? Add cudaDeviceSynchronize();
```

### Getting slow results? Check:
```
1. Occupancy too low? Reduce registers or shared memory
2. Memory bottleneck? Profile with Nsight
3. Bandwidth limited? Use shared memory or fusion
4. Register spilling? Reduce work per thread
5. Bad memory access? Check coalescing
```

### Debugging strategy:
```
1. Add printf() statements in kernel
2. Reduce problem size for easier debugging
3. Use cuda-gdb for breakpoints
4. Check cudaGetLastError() after launches
5. Use Nsight Visual Profiler
```

---

## Networking & Community

### Forums and Communities
- **NVIDIA Developer Forums**: https://forums.developer.nvidia.com/
- **CUDA tag on Stack Overflow**: https://stackoverflow.com/questions/tagged/cuda
- **Reddit r/cuda**: https://reddit.com/r/cuda
- **GPU Computing Google Group**: https://groups.google.com/g/gpucomputing

### Events to Attend
- [ ] GTC (GPU Technology Conference) - yearly, many free talks
- [ ] Local meetups on GPU computing
- [ ] CUDA workshops and webinars
- [ ] Local university seminars

### People to Follow
- NVIDIA CEO Jensen Huang
- GPU computing researchers
- PyTorch core maintainers
- Authors of your favorite papers

---

## Final Checklist Before Job Applications

- [ ] Built 3-5 impressive GPU projects
- [ ] GitHub profile is polished
- [ ] Can explain CUDA concepts clearly
- [ ] Can implement basic kernels quickly
- [ ] Understand GPU optimization deeply
- [ ] Read at least 2 GPU computing books
- [ ] Completed relevant online courses
- [ ] Contributed to open source
- [ ] Written blog posts on GPU programming
- [ ] Can discuss trade-offs knowledgeably

---

**Last Updated**: June 2026
**Your Start Date**: __/__/____
**Target Completion**: __/__/____

**Remember: Consistency beats intensity. 
30 minutes daily for a year > 8 hours once a month.**
