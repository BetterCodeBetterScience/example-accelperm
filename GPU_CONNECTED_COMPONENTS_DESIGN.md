# GPU-Accelerated Connected Components Module Design

## Overview

Create a high-performance C++/CUDA/Metal module for connected components analysis that can be called from Python, specifically optimized for TFCE processing in neuroimaging applications.

## Architecture

```
┌─────────────────────────────────────────┐
│           Python Interface             │
│  accelperm.core.gpu_connected_components │
├─────────────────────────────────────────┤
│           Python Bindings              │
│         (pybind11 or ctypes)           │
├─────────────────────────────────────────┤
│             C++ Core API               │
│    - Memory management                 │
│    - Device selection (CUDA/Metal)     │
│    - Fallback to CPU                   │
├─────────────────────────────────────────┤
│        GPU Implementations             │
│  ┌─────────────┐ ┌─────────────────┐   │
│  │ CUDA        │ │ Metal (MPS)     │   │
│  │ Kernels     │ │ Compute Shaders │   │
│  └─────────────┘ └─────────────────┘   │
├─────────────────────────────────────────┤
│         CPU Fallback                   │
│    FSL-compatible implementation       │
└─────────────────────────────────────────┘
```

## Key Design Principles

### 1. FSL Compatibility
- Exact same algorithm and results as FSL's `nonunique_component_labels()` + `relabel_components_uniquely()`
- Support for 6, 18, and 26 connectivity
- Handle all edge cases and data types FSL supports

### 2. Multi-Platform GPU Support
- **CUDA**: For NVIDIA GPUs with cuCIM integration if available
- **Metal Performance Shaders**: For Apple Silicon GPUs
- **CPU Fallback**: High-performance parallel CPU version for compatibility

### 3. TFCE-Optimized Interface
```cpp
// Batch processing interface for TFCE
class GPUConnectedComponents {
public:
    // Initialize with device selection
    GPUConnectedComponents(Device device = Device::AUTO);
    
    // Single image connected components
    ConnectedComponentsResult compute_components(
        const float* data,
        const int* dimensions,
        int connectivity = 6
    );
    
    // Batch processing for TFCE (key optimization)
    std::vector<ConnectedComponentsResult> compute_components_batch(
        const std::vector<const float*>& thresholded_images,
        const int* dimensions,
        int connectivity = 6
    );
    
    // Memory-efficient streaming for large permutation sets
    void process_tfce_stream(
        const float* stat_map,
        const int* dimensions,
        const float* thresholds,
        int num_thresholds,
        float* tfce_output,
        int connectivity = 6
    );
};
```

### 4. Performance Optimizations

#### GPU Memory Management
```cpp
class GPUMemoryPool {
    // Pre-allocate GPU memory for common neuroimaging dimensions
    // Reuse buffers across TFCE iterations
    // Smart chunking for large datasets
};
```

#### Algorithmic Optimizations
```cpp
// Union-Find with path compression (GPU-friendly)
class UnionFind {
    // GPU kernel for parallel union-find operations
    // Optimized for 3D grid connectivity patterns
};

// Two-phase GPU algorithm
Phase1_InitialLabeling();    // Parallel initial label assignment
Phase2_EquivalenceResolve(); // Parallel equivalence resolution
```

## Implementation Strategy

### Phase 1: Core C++ Module (Week 1)
```cpp
// File: src/accelperm/native/gpu_connected_components.hpp
class GPUConnectedComponents {
private:
    Device device_;
    std::unique_ptr<GPUMemoryPool> memory_pool_;
    std::unique_ptr<ConnectedComponentsKernel> kernel_;
    
public:
    // FSL-compatible interface
    std::pair<std::vector<int>, std::vector<int>> 
    connected_components_fsl_compatible(
        const std::vector<float>& data,
        const std::vector<int>& dimensions,
        int connectivity
    );
};
```

### Phase 2: CUDA Implementation (Week 2)
```cuda
// File: src/accelperm/native/cuda_connected_components.cu
__global__ void initial_labeling_kernel(
    const float* __restrict__ data,
    int* __restrict__ labels,
    const int3 dimensions,
    const int connectivity
);

__global__ void equivalence_resolution_kernel(
    int* __restrict__ labels,
    int* __restrict__ equivalence_table,
    const int3 dimensions
);
```

### Phase 3: Metal Performance Shaders (Week 3)
```metal
// File: src/accelperm/native/metal_connected_components.metal
kernel void initial_labeling_kernel(
    constant float* data [[buffer(0)]],
    device int* labels [[buffer(1)]],
    constant int3& dimensions [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
);
```

### Phase 4: Python Bindings (Week 4)
```python
# File: src/accelperm/core/gpu_connected_components.py
import ctypes
from enum import Enum

class Device(Enum):
    AUTO = 0
    CUDA = 1
    METAL = 2
    CPU = 3

class GPUConnectedComponents:
    def __init__(self, device: Device = Device.AUTO):
        self._lib = ctypes.CDLL('./gpu_connected_components.so')
        self._setup_ctypes_interface()
    
    def compute_components(
        self, 
        data: np.ndarray, 
        connectivity: int = 6
    ) -> tuple[np.ndarray, np.ndarray]:
        # Direct interface to C++ implementation
        pass
```

## Expected Performance Improvements

### Baseline Measurements (from our profiling):
- **Current AccelPerm TFCE**: 0.16-2.35s per permutation
- **FSL randomise TFCE**: 0.06s per permutation (entire pipeline!)

### Target Performance:
- **GPU Connected Components**: <0.01s per threshold (~100x speedup)
- **Complete TFCE with GPU CC**: <0.02s per permutation (>10x faster than FSL)
- **2500 permutation dataset**: 50s vs 15 hours current time

### Memory Requirements:
- **GPU Memory**: ~2GB for 250k voxel dataset
- **CPU Memory**: Minimal due to streaming approach
- **Fallback**: Automatic switching for large datasets

## Development Milestones

### Week 1: Foundation
- [ ] C++ module structure with CMake build
- [ ] Basic CPU implementation matching FSL exactly
- [ ] Python bindings with ctypes/pybind11
- [ ] Unit tests comparing against FSL output

### Week 2: CUDA Acceleration
- [ ] CUDA kernel implementation
- [ ] Union-find GPU algorithm
- [ ] Memory pool management
- [ ] Performance benchmarking vs CPU

### Week 3: Metal Performance Shaders
- [ ] Metal compute shaders for Apple Silicon
- [ ] MPS integration with PyTorch tensors
- [ ] Cross-platform device selection
- [ ] Comprehensive testing

### Week 4: Integration & Optimization
- [ ] Integration with existing AccelPerm TFCE
- [ ] Batch processing optimization
- [ ] Memory usage optimization
- [ ] Documentation and examples

## Technical Challenges & Solutions

### Challenge 1: GPU Union-Find Algorithm
**Problem**: Traditional union-find is inherently serial
**Solution**: 
- Use parallel GPU union-find with atomic operations
- Implement multiple passes for equivalence resolution
- Fall back to CPU for complex cases

### Challenge 2: Memory Bandwidth
**Problem**: Connected components requires global memory access
**Solution**:
- Use shared memory for local neighborhoods
- Implement tiling for large volumes
- Stream processing for memory-limited scenarios

### Challenge 3: Cross-Platform Compatibility
**Problem**: CUDA vs Metal vs CPU implementations
**Solution**:
- Abstract interface hiding implementation details
- Runtime device detection and selection
- Comprehensive fallback mechanisms

## Integration with AccelPerm

```python
# Modified src/accelperm/core/tfce.py
from accelperm.core.gpu_connected_components import GPUConnectedComponents

class TFCEProcessor:
    def __init__(self, use_gpu_cc: bool = True):
        if use_gpu_cc:
            self.gpu_cc = GPUConnectedComponents()
        
    def enhance(self, stat_map, spatial_shape, **kwargs):
        if hasattr(self, 'gpu_cc'):
            # Use GPU-accelerated connected components
            return self._enhance_with_gpu_cc(stat_map, spatial_shape, **kwargs)
        else:
            # Fall back to existing scipy implementation
            return self._enhance_with_scipy(stat_map, spatial_shape, **kwargs)
```

## Success Metrics

1. **Statistical Accuracy**: 100% correlation with FSL connected components output
2. **Performance**: >50x speedup over scipy.ndimage.label
3. **Memory Efficiency**: Support for datasets up to 4M voxels on 8GB GPU
4. **Compatibility**: Works on CUDA, MPS, and CPU backends
5. **Integration**: Seamless drop-in replacement in existing TFCE pipeline

This approach directly addresses the 97.2% TFCE bottleneck we identified by replacing the slowest component (connected components analysis) with a purpose-built GPU-accelerated solution that maintains perfect FSL compatibility.