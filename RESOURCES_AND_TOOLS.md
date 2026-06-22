# CUDA Learning Resources and Tools
## Comprehensive Collection of Vetted Materials

---

## Table of Contents
1. [Official NVIDIA Resources](#official-nvidia-resources)
2. [Online Courses](#online-courses)
3. [Books and Documentation](#books-and-documentation)
4. [YouTube Channels](#youtube-channels)
5. [GitHub Repositories](#github-repositories)
6. [Tools and Software](#tools-and-software)
7. [Communities and Forums](#communities-and-forums)
8. [Research Papers](#research-papers)
9. [Benchmarking Resources](#benchmarking-resources)
10. [AI Framework Documentation](#ai-framework-documentation)

---

## Official NVIDIA Resources

### NVIDIA CUDA Toolkit
- **Download**: https://developer.nvidia.com/cuda-downloads
- **Latest Version**: CUDA 12.x
- **What you get**: Compiler, libraries, SDK
- **Required for**: All CUDA development
- **Size**: ~2-3 GB
- **Installation time**: 30 minutes
- **Recommendation**: Download and install first thing

### NVIDIA CUDA Documentation
- **Main Docs**: https://docs.nvidia.com/cuda/
- **Programming Guide**: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- **API Reference**: https://docs.nvidia.com/cuda/cuda-runtime-api/
- **Best for**: Official reference (sometimes dense)
- **Updates**: Updated with each CUDA release
- **Sections to start**: "Programming Model", "Memory Hierarchy"

### NVIDIA cuBLAS Documentation
- **URL**: https://docs.nvidia.com/cuda/cublas/
- **What it covers**: Matrix operations library
- **When to use**: After learning basic CUDA
- **Level**: Intermediate
- **Performance**: Near-optimal GEMM (matrix multiply)

### NVIDIA cuDNN Documentation
- **URL**: https://docs.nvidia.com/deeplearning/cudnn/
- **What it covers**: Deep learning library
- **When to use**: For neural network operations
- **Level**: Advanced
- **Integration**: Used by PyTorch, TensorFlow internally

### NVIDIA Developer Portal
- **URL**: https://developer.nvidia.com/
- **Sections**: 
  - CUDA zone
  - Developer blog
  - Webinars and events
  - Technical documentation
- **Updates**: News on latest GPU hardware
- **Community**: Connect with other developers

### NVIDIA Samples
- **GitHub**: https://github.com/NVIDIA/cuda-samples
- **Contains**: ~40+ example programs
- **Difficulty**: Beginner to Advanced
- **Quality**: Official, well-maintained
- **Learning**: Perfect for studying real code
- **First samples to try**:
  1. `samples/1_Utilities/deviceQuery/`
  2. `samples/1_Utilities/bandwidthTest/`
  3. `samples/2_Concepts_and_Techniques/simpleAdd/`

### NVIDIA GTC (GPU Technology Conference)
- **URL**: https://www.nvidia.com/en-us/gtc/
- **Format**: Online talks (many free)
- **Content**: 
  - Deep learning optimization
  - GPU architecture
  - CUDA programming
  - Research presentations
- **Best part**: YouTube channel with archive
- **Duration**: 15-50 minutes per talk
- **Recommendation**: Watch 1-2 talks per week

### NVIDIA Blog
- **URL**: https://developer.nvidia.com/blog
- **Content**: 
  - Technical deep dives
  - Performance optimization tips
  - New feature announcements
- **Frequency**: Multiple posts per week
- **Audience**: Intermediate to Advanced

---

## Online Courses

### Udacity - Intro to Parallel Programming
- **URL**: https://www.udacity.com/course/intro-to-parallel-programming--cs344
- **Platform**: Udacity (free)
- **Instructors**: Dr. David Luebke, Nvidia
- **Duration**: 30-40 hours
- **Level**: Beginner
- **Content**:
  - CUDA fundamentals
  - Memory management
  - Optimization basics
- **Hands-on**: Yes, with assignments
- **Recommendation**: BEST free course for starting
- **Prerequisites**: C++ comfort

### Coursera - Parallel Computing
- **URL**: Search "parallel computing" on Coursera
- **Providers**: Various universities
- **Duration**: 4-6 weeks
- **Level**: Beginner to Intermediate
- **Cost**: Free to audit (paid certificate)
- **Quality**: Academic rigor

### edX - Parallel Programming
- **URL**: https://www.edx.org
- **Search**: "GPU programming" or "CUDA"
- **Institutions**: Various universities (UC Irvine, etc.)
- **Duration**: Variable (usually 8-12 weeks)
- **Level**: Intermediate
- **Cost**: Free to audit

### Fast.ai - Practical Deep Learning
- **URL**: https://course.fast.ai/
- **Platform**: Free video course
- **GPU section**: "Why CPUs need GPUs" lectures
- **Level**: Intermediate (assumes DL knowledge)
- **Content**: GPU acceleration for deep learning
- **Quality**: Excellent, practical focus

### NVIDIA Official CUDA Training
- **Format**: Instructor-led or self-paced
- **URL**: https://developer.nvidia.com/training/
- **Options**:
  - Free fundamentals course
  - Paid advanced courses
- **Duration**: Varies (2 hours to 2 weeks)
- **Format**: Video + hands-on labs
- **Recommendation**: Official but more formal

### LinkedIn Learning - CUDA Programming
- **URL**: https://www.linkedin.com/learning/
- **Courses**: Several CUDA courses available
- **Duration**: 1-2 hours each
- **Level**: Beginner
- **Format**: Video-based
- **Access**: Requires LinkedIn Learning subscription

### YouTube Learning Channels
**See YouTube Channels section below**

---

## Books and Documentation

### Essential Books

#### 1. "Professional CUDA C Programming" ⭐ RECOMMENDED
- **Authors**: John Cheng, Max Grossman, Ty McKercher
- **Publisher**: Wrox
- **Pages**: 560
- **Level**: Beginner to Intermediate
- **Cost**: $40-60
- **Content**:
  - CUDA fundamentals with examples
  - Memory optimization
  - Profiling and debugging
  - Real-world applications
- **Progression**: Progressive difficulty
- **Code**: Excellent working examples
- **Best for**: Learning from fundamentals
- **Time to read**: 40-60 hours (with practice)
- **Why get it**: Most comprehensive practical guide

#### 2. "CUDA by Example" ⭐ BEGINNER-FRIENDLY
- **Authors**: Jason Sanders, Edward Kandrot
- **Publisher**: Addison-Wesley
- **Pages**: 400
- **Level**: Beginner
- **Cost**: $30-50
- **Content**:
  - Very gentle introduction
  - Lots of visual explanations
  - Step-by-step examples
- **Style**: Highly accessible
- **Code**: Many working examples
- **Best for**: Absolute beginners
- **Time to read**: 30-40 hours
- **Why get it**: Easiest to learn from

#### 3. "GPU Gems" Series (3 volumes)
- **Volumes**: 
  1. GPU Gems
  2. GPU Gems 2
  3. GPU Gems 3
- **Publisher**: Addison-Wesley
- **Cost**: $30-50 each
- **Content**: 
  - GPU programming techniques
  - Graphics algorithms (also useful for compute)
  - Physics simulations
  - Optimization case studies
- **Level**: Intermediate to Advanced
- **Best for**: Algorithm implementation
- **Why get it**: Real-world algorithms

#### 4. "Programming Massively Parallel Processors"
- **Authors**: David B. Kirk, Wen-mei Hwu
- **Publisher**: Morgan Kaufmann
- **Pages**: 500+
- **Level**: Intermediate (academic)
- **Cost**: $60-80
- **Content**:
  - Deep technical foundations
  - Hardware architecture details
  - Algorithm design patterns
- **Approach**: Theory + practice
- **Best for**: Understanding deep concepts
- **Time to read**: 50-70 hours

#### 5. "The CUDA Handbook" ⭐ FOR REFERENCE
- **Authors**: Nicholas Wilt
- **Publisher**: Pearson
- **Pages**: 600+
- **Level**: Advanced (reference)
- **Cost**: $40-60
- **Purpose**: Comprehensive reference, not tutorial
- **Best for**: Looking up specific topics
- **Why get it**: When you get stuck

### Online Documentation Books

#### NVIDIA's Official Guides (Free PDFs)
1. **CUDA C++ Programming Guide**
   - URL: In CUDA Toolkit download
   - Pages: 400+
   - Comprehensive API reference
   
2. **CUDA Best Practices Guide**
   - URL: In CUDA Toolkit download
   - Pages: 100+
   - Optimization tips
   
3. **CUDA Runtime API Reference**
   - URL: https://docs.nvidia.com/cuda/
   - Pages: Extensive
   - Function-by-function reference

---

## YouTube Channels

### NVIDIA Official Channel
- **Channel**: NVIDIA Developer
- **URL**: https://www.youtube.com/@NVIDIADeveloper
- **Content**: 
  - GTC talks (all types of GPU topics)
  - CUDA tutorials
  - Performance optimization
  - New hardware announcements
- **Videos**: 100+ hours of content
- **Quality**: Official, high-quality
- **Best for**: 
  - Advanced concepts
  - Latest techniques
  - Industry insights
- **Recommendation**: Subscribe and watch weekly

### TheCherno - Graphics Programming
- **Channel**: The Cherno
- **URL**: https://www.youtube.com/@thecherno
- **Content**:
  - C++ from basics
  - Graphics and GPU fundamentals
  - OpenGL and Vulkan
- **CUDA coverage**: Limited but excellent
- **Quality**: Very high production
- **Best for**: Understanding GPU concepts visually
- **Duration**: 5-30 minutes per video
- **Recommendation**: Great for visual learners

### CppCon Conference Videos
- **Channel**: CppCon
- **URL**: https://www.youtube.com/@CppCon
- **Content**:
  - GPU programming talks
  - Performance optimization
  - Parallel computing
- **Format**: Conference talks (40-60 min)
- **Level**: Intermediate to Advanced
- **Quality**: Professional speakers
- **Best for**: Advanced topics and techniques

### Computerphile
- **Channel**: Computerphile
- **URL**: https://www.youtube.com/@computerphile
- **Content**:
  - How GPUs work (several videos)
  - Hardware architecture
  - General computing concepts
- **Quality**: Excellent explanations
- **Duration**: 10-20 minutes
- **Best for**: Understanding fundamentals

### 3Blue1Brown
- **Channel**: 3Blue1Brown
- **URL**: https://www.youtube.com/@3blue1brown
- **Content**:
  - Linear algebra (foundation for CUDA)
  - Machine learning (context for AI)
  - Math visualizations
- **Quality**: Outstanding (top-tier educational)
- **Duration**: 10-20 minutes
- **Best for**: Mathematical foundations
- **Not CUDA-specific**: But essential for understanding

### MIT OpenCourseWare - Parallel Computing
- **Channel**: MIT OpenCourseWare
- **URL**: https://www.youtube.com/@MIT
- **Content**: Lectures from actual courses
- **Level**: University-level (Intermediate)
- **Quality**: Academic rigor
- **Duration**: 50-60 minutes per lecture
- **Best for**: Deep understanding

---

## GitHub Repositories

### Official NVIDIA Repositories

#### NVIDIA CUDA Samples
- **URL**: https://github.com/NVIDIA/cuda-samples
- **What**: Example programs from beginner to advanced
- **Size**: 40+ samples
- **Language**: CUDA C++
- **Level**: All levels
- **Best for**: Learning by example
- **Quality**: Official, well-maintained
- **Recommendation**: MUST clone and study
- **Stars**: 3000+

#### NVIDIA APEX (Automatic Mixed Precision)
- **URL**: https://github.com/NVIDIA/apex
- **What**: Mixed precision training toolkit
- **Focus**: Deep learning optimization
- **Level**: Intermediate to Advanced
- **Language**: Python with CUDA kernels
- **Best for**: DL training optimization

#### NVIDIA Megatron-LM
- **URL**: https://github.com/NVIDIA/Megatron-LM
- **What**: Large language model training framework
- **Focus**: Multi-GPU training, optimization
- **Level**: Advanced
- **Quality**: Production code
- **Best for**: Understanding LLM training

### Comprehensive Learning Repositories

#### CudaTutorial.org (GitHub)
- **URL**: https://github.com/kunaldawn/cuda-tutorial
- **What**: Tutorial repository with examples
- **Level**: Beginner to Intermediate
- **Content**: Theory + code + explanations
- **Best for**: Structured learning
- **Stars**: 500+

#### OpenGL/Graphics + CUDA Mix
- Many graphics tutorials have CUDA sections
- **Why useful**: Visual feedback helps learning
- **Example**: Particle systems, ray tracing

### AI/ML Framework Repositories

#### PyTorch
- **URL**: https://github.com/pytorch/pytorch
- **Why study**: See how professional framework uses CUDA
- **File**: `aten/src/ATen/native/cuda/` for kernels
- **Level**: Advanced
- **Learning**: Study one operation end-to-end
- **Quality**: Production code
- **Stars**: 70000+

#### TensorFlow
- **URL**: https://github.com/tensorflow/tensorflow
- **What**: Tensor computing framework
- **Kernels**: In `tensorflow/core/kernels/gpu_device_ops.cc`
- **Level**: Advanced
- **Quality**: Industry-leading

#### Flash Attention
- **URL**: https://github.com/HazyResearch/flash-attention
- **What**: Optimized attention kernel
- **Focus**: Memory-efficient attention
- **Level**: Advanced
- **Learning**: Study optimized attention implementation
- **Stars**: 10000+

### Algorithm Implementation Repositories

#### CUB (CUDA Unbound)
- **URL**: https://github.com/NVIDIA/cub
- **What**: Reusable CUDA algorithms
- **Algorithms**: Reduction, scan, sort, radix sort
- **Quality**: Highly optimized
- **Level**: Intermediate
- **Learning**: See how experts optimize

#### Thrust
- **URL**: https://github.com/NVIDIA/thrust
- **What**: High-level parallel algorithm library
- **Interface**: STL-like for GPU
- **Purpose**: Easier GPU programming
- **Level**: Beginner to Intermediate
- **Learning**: Abstraction patterns

---

## Tools and Software

### Development and Compilation

#### NVIDIA CUDA Toolkit (Essential)
- **What**: Complete CUDA development kit
- **Includes**:
  - nvcc compiler
  - CUDA libraries (cuBLAS, cuDNN, etc.)
  - Documentation
  - Sample code
- **Download**: https://developer.nvidia.com/cuda-downloads
- **Size**: 2-3 GB
- **Cost**: FREE
- **Required for**: All CUDA work

#### cuDNN (Deep Learning Library)
- **What**: Highly optimized DL operations
- **Operations**: Conv, pooling, activation, RNN, attention
- **Download**: https://developer.nvidia.com/cudnn
- **Cost**: FREE (requires login)
- **When needed**: After learning basic CUDA
- **Size**: ~2 GB

#### TensorRT (Inference Optimization)
- **What**: High-performance inference engine
- **Purpose**: Convert models to optimized GPU code
- **Download**: https://developer.nvidia.com/tensorrt
- **Cost**: FREE
- **Performance**: 10-40x inference speedup
- **When needed**: For production inference

### Profiling and Performance Analysis

#### NVIDIA Nsight Compute (Essential)
- **What**: Interactive profiler for CUDA kernels
- **Usage**: `ncu ./program`
- **Metrics**:
  - Memory bandwidth utilization
  - Occupancy
  - Register usage
  - Cache hit rates
  - Roofline model
- **UI**: GUI and command-line
- **Cost**: FREE
- **Installation**: Included with CUDA Toolkit
- **Best for**: Detailed kernel analysis
- **Learning curve**: Moderate (powerful tool)
- **Recommendation**: MUST learn to use

#### NVIDIA Nsight Systems
- **What**: System-wide performance profiler
- **Scope**: GPU + CPU + Memory + I/O
- **Usage**: `nsys profile ./program`
- **Visualization**: Timeline view
- **Cost**: FREE
- **Purpose**: End-to-end system analysis
- **Best for**: Identifying bottlenecks

#### NVIDIA Nsight Visual Studio Edition (For Windows)
- **What**: IDE plugin for VS 2019/2022
- **Features**:
  - Kernel debugging
  - Source-level debugging
  - Profiling integration
- **Cost**: FREE
- **Platform**: Windows only
- **Best for**: Windows developers

#### cuda-gdb (GPU Debugger)
- **What**: Command-line debugger for CUDA
- **Usage**: Similar to gdb
- **Features**:
  - Breakpoints in kernels
  - Step through code
  - Memory inspection
- **Cost**: FREE
- **Learning curve**: Moderate (if know gdb)
- **Best for**: Debugging kernel logic

#### NVIDIA Parallel Nsight (Legacy)
- **Status**: Replaced by newer tools
- **Still useful for**: Historical reference

### Development Environments

#### Visual Studio Code
- **Download**: https://code.microsoft.com/
- **Cost**: FREE
- **CUDA extension**: "CUDA" by Parallel ForAll
- **Setup**: Easy
- **Best for**: Modern, lightweight development
- **Recommendation**: Good choice for beginners

#### Visual Studio 2022 (Windows)
- **Download**: https://visualstudio.microsoft.com/
- **Cost**: FREE (Community edition) or paid
- **CUDA support**: Built-in templates
- **Best for**: Windows development
- **Size**: Large installation

#### JetBrains CLion
- **Cost**: $99/year or free with Student license
- **CUDA support**: Good
- **Best for**: Professional development
- **Features**: Excellent IDE features

#### Vim/Emacs + Makefile
- **Cost**: FREE
- **Setup**: Manual
- **Best for**: Advanced developers
- **Learning curve**: Steep

### GPU Cloud Services (For those without local GPU)

#### Google Colab
- **URL**: https://colab.research.google.com/
- **Cost**: FREE (limited) or Pro
- **GPU**: Tesla T4 or A100 (Pro)
- **Time limit**: 12 hours per session
- **Best for**: Quick experimentation
- **Jupyter**: Built-in
- **CUDA**: Pre-installed
- **Recommendation**: Start here if no local GPU

#### AWS EC2 GPU Instances
- **URL**: https://aws.amazon.com/ec2/
- **GPU options**: p3, g4, g5 instances
- **Cost**: $0.24-$24.48/hour depending on GPU
- **Best for**: Production workloads
- **Free tier**: 750 hours first year (limited)

#### Lambda Labs
- **URL**: https://lambdalabs.com/
- **Cost**: $0.29-$0.97/hour for various GPUs
- **Best for**: Budget-conscious learning
- **Jupyter**: Available
- **Fast setup**: Quick deployment

#### Paperspace Gradient
- **URL**: https://www.paperspace.com/gradient
- **Cost**: $0.50-$15/hour
- **Jupyter**: Built-in
- **Best for**: Educational projects
- **Free tier**: Limited options

#### NVIDIA's Free Cloud
- **URL**: https://www.nvidia.com/en-us/data-center/gpu-cloud-computing/
- **Options**: Limited free tier
- **Best for**: Trying NVIDIA services

### Utilities

#### NVIDIA GPU Monitoring
```bash
# Real-time GPU monitoring
watch nvidia-smi

# Continuous display
nvidia-smi -l 1

# Detailed metrics
nvidia-smi dmon
```

#### GCC Compiler (Linux)
- **Command**: `gcc`, `g++`
- **For**: Compiling C/C++ host code
- **Cost**: FREE, open-source
- **Installation**: `sudo apt-get install build-essential`

#### CMake
- **What**: Build system
- **Cost**: FREE
- **For**: Managing complex projects
- **CUDA support**: Built-in

---

## Communities and Forums

### Official NVIDIA Communities

#### NVIDIA Developer Forums
- **URL**: https://forums.developer.nvidia.com/
- **Sections**: 
  - CUDA Programming and Development
  - GPU-Accelerated Libraries
  - Deep Learning Frameworks
- **Response time**: Usually within 24 hours
- **Moderation**: Good, official NVIDIA presence
- **Quality**: High
- **Best for**: Official questions and support

#### NVIDIA GTC Community
- **URL**: https://www.nvidia.com/en-us/gtc/
- **Format**: Online conference with discussion threads
- **Content**: Talks from experts
- **Networking**: Connect with practitioners

### Stack Overflow
- **URL**: https://stackoverflow.com/
- **Tag**: [cuda]
- **Best for**: Specific programming questions
- **Response quality**: Varies
- **Tips**: 
  - Search first, many questions answered
  - Include error messages
  - Show minimal reproducible example
- **Community size**: Large, active

### Reddit Communities

#### r/cuda
- **URL**: https://reddit.com/r/cuda
- **Topic**: CUDA programming discussion
- **Activity**: Moderate (growing)
- **Community**: Friendly, helpful
- **Best for**: Questions, discussions, project sharing

#### r/GPU_Computing
- **URL**: https://reddit.com/r/GPU_Computing
- **Topic**: GPU computing broadly
- **Activity**: Moderate
- **Best for**: Broader GPU topics

#### r/MachineLearning
- **URL**: https://reddit.com/r/MachineLearning
- **Topic**: ML and deep learning
- **Activity**: Very high
- **Best for**: ML applications of CUDA

#### r/learnprogramming
- **URL**: https://reddit.com/r/learnprogramming
- **Topic**: Learning to program
- **Activity**: Very high
- **Best for**: General programming help

### Academic Communities

#### arXiv
- **URL**: https://arxiv.org/
- **Sections**: cs.DC (distributed computing), cs.LG (learning)
- **Content**: Pre-print research papers
- **Best for**: Latest research on GPU algorithms
- **Cost**: FREE
- **Quality**: Research-grade

#### GitHub Discussions
- **Format**: Discussions in open-source projects
- **Platforms**: CUDA samples, framework repos
- **Best for**: Project-specific questions

### Local Communities

#### Meetups
- **Site**: https://www.meetup.com/
- **Search**: "GPU programming", "CUDA", "deep learning"
- **Format**: In-person meetings
- **Benefits**: Networking, learning from experts
- **Cost**: Usually FREE

#### University Seminars
- **Format**: Open seminars/lectures
- **Find**: Local university websites
- **Content**: Research presentations
- **Cost**: Usually FREE

---

## Research Papers

### Foundational Papers

#### GPU Architecture Papers
1. "NVIDIA Tesla: A Unified Graphics and Computing Architecture"
   - Seminal paper on GPU computing
   - Download: NVIDIA white papers section
   
2. "Programming GPUs with Parallel Thread Execution"
   - Understanding GPU execution model
   - Published: Parallel Computing, 2016

3. "Understanding Latency Hiding on GPUs"
   - Performance fundamentals
   - Citation: In most GPU papers

### Optimization Papers

#### Memory and Bandwidth
- "Roofline: An Insightful Visual Performance Model for Floating-Point Programs" (S. Williams et al.)
- Shows peak performance theoretical limits
- URL: https://www.eecs.berkeley.edu/~sbruce/

#### Kernel Optimization
- "Optimizing Parallel Reduction in CUDA" (M. Harris)
- NVIDIA whitepaper
- URL: nvidia.com (search for "reduction")

#### Algorithm Papers
- "CUB: Cooperative Unbound - A Portable Library of Reusable Building Blocks for Parallel Algorithms on GPUs" (D. B. Merrill)
- Understanding algorithm design patterns

### Deep Learning Optimization Papers

#### Attention Optimization
- "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness" (T. Dao et al.)
- GitHub: HazyResearch/flash-attention
- Impact: 2-4x speedup on transformers
- Must-read for attention optimization

#### Mixed Precision Training
- "Mixed Precision Training" (P. Micikevicius et al.)
- NVIDIA research
- Critical for understanding FP16 training

#### Distributed Training
- "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism" (M. Shoeybi et al.)
- GitHub: NVIDIA/Megatron-LM
- Shows production optimization techniques

### Where to Find Papers

1. **arXiv** (https://arxiv.org/)
   - Latest research (pre-print)
   - Free access
   
2. **Google Scholar** (https://scholar.google.com/)
   - Search academic papers
   - Often links to free PDFs
   
3. **NVIDIA Research** (https://research.nvidia.com/)
   - Official NVIDIA papers
   - Deep learning optimization
   
4. **Papers with Code** (https://paperswithcode.com/)
   - Papers + implementations
   - GPU-related papers tagged

---

## Benchmarking Resources

### NVIDIA Benchmarks

#### MLPerf
- **URL**: https://mlperf.org/
- **What**: Standard ML benchmarks
- **Includes**: Training and inference
- **Importance**: Industry standard
- **Usage**: Compare your implementation against reference

#### NVIDIA Benchmarks
- **URL**: https://developer.nvidia.com/
- **Content**: Various benchmark suites
- **Purpose**: Validate GPU performance

#### Bandwidth Test (in CUDA Samples)
- **Location**: `samples/1_Utilities/bandwidthTest/`
- **What**: Test GPU memory bandwidth
- **Important for**: Understanding memory performance

### Performance Monitoring Tools

#### nvidia-smi
```bash
# Basic status
nvidia-smi

# Continuous monitoring
watch -n 1 nvidia-smi

# Power consumption
nvidia-smi -q -d POWER
```

#### Nsight Compute Export
- Export metrics to CSV
- Analyze trends
- Compare different kernel versions

---

## AI Framework Documentation

### PyTorch CUDA Documentation
- **URL**: https://pytorch.org/docs/stable/cuda.html
- **Sections**:
  - CUDA Semantics
  - Memory Management
  - Mixed Precision
- **Custom kernels**: https://pytorch.org/tutorials/advanced/cpp_extension.html

### TensorFlow GPU Support
- **URL**: https://www.tensorflow.org/guide/gpu
- **Setup**: Installation and configuration
- **Memory**: GPU memory management
- **Custom ops**: Building custom GPU operations

### JAX GPU Documentation
- **URL**: https://jax.readthedocs.io/
- **Unique**: Functional approach to GPU programming
- **XLA**: Compiler for optimization

---

## Learning Path Recommendation

### Week 1: Foundation
- [ ] Read CUDA_KERNEL_LEARNING_ROADMAP
- [ ] Watch 2-3 Computerphile GPU videos
- [ ] Explore NVIDIA Developer site

### Week 2: Installation & Setup
- [ ] Install CUDA Toolkit
- [ ] Install cuDNN
- [ ] Setup development environment (VS Code or IDE)
- [ ] Run NVIDIA samples

### Week 3: First Concepts
- [ ] Read "CUDA by Example" (Chapter 1)
- [ ] Watch Udacity Lesson 1-2
- [ ] Compile and run hello_cuda sample

### Week 4-6: Active Learning
- [ ] Read PRACTICAL_GETTING_STARTED
- [ ] Write Programs 1-3
- [ ] Complete Udacity course
- [ ] Read "Professional CUDA C Programming" (Chapter 1-4)

### Week 7+: Deep Dive
- [ ] Advanced optimization (GPU Gems)
- [ ] Study PyTorch/TensorFlow implementations
- [ ] Read research papers
- [ ] Build portfolio projects
- [ ] Contribute to open source

---

## Resource Tracking Template

Use this to track your progress through resources:

### Books
- [ ] Book: _______________
  - Chapters read: ___/___
  - Start date: __/__/__
  - End date: __/__/__
  - Notes: ________________

### Courses
- [ ] Course: _______________
  - Progress: ___%
  - Start date: __/__/__
  - End date: __/__/__
  - GitHub repo: ____________

### YouTube
- [ ] Channel: _______________
  - Videos watched: ___
  - Favorites: _____________
  - Date: __/__/__

### GitHub Projects
- [ ] Project: _______________
  - Stars: ___
  - Learned: _____________
  - Code studied: ___/__ files
  - Date: __/__/__

---

## Quick Access Bookmarks

**Save these links in your browser:**

1. https://docs.nvidia.com/cuda/ (Official Docs)
2. https://github.com/NVIDIA/cuda-samples (Samples)
3. https://forums.developer.nvidia.com/ (Forum)
4. https://www.nvidia.com/en-us/gtc/ (Talks)
5. https://stackoverflow.com/questions/tagged/cuda (Q&A)

---

**Last Updated**: June 2026
**Total Resources Listed**: 100+
**Next step**: Choose one resource to start with today!
