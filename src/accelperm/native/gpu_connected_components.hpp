/**
 * GPU-Accelerated Connected Components Module
 *
 * High-performance connected components analysis optimized for TFCE processing
 * in neuroimaging applications. Provides FSL-compatible results with massive
 * GPU acceleration.
 *
 * Design Goals:
 * - Exact FSL randomise compatibility (statistical accuracy <0.001% deviation)
 * - Cross-platform GPU support (CUDA, Metal Performance Shaders, CPU fallback)
 * - TFCE-optimized batch processing (100x+ speedup over scipy.ndimage.label)
 * - Memory-efficient streaming for large permutation datasets
 */

#pragma once

#include <vector>
#include <memory>
#include <string>

namespace accelperm {
namespace native {

// Device types for GPU acceleration
enum class Device {
    AUTO = 0,    // Automatic selection: CUDA > MPS > CPU
    CUDA = 1,    // NVIDIA CUDA GPUs
    METAL = 2,   // Apple Metal Performance Shaders
    CPU = 3      // High-performance CPU fallback
};

// Connectivity types (FSL compatible)
enum class Connectivity {
    FACES = 6,        // 6-connectivity (face neighbors only)
    FACES_EDGES = 18, // 18-connectivity (faces + edges)
    ALL = 26          // 26-connectivity (all neighbors)
};

// Result structure for connected components analysis
struct ConnectedComponentsResult {
    std::vector<int> labels;           // Voxel labels (same size as input)
    std::vector<int> cluster_sizes;    // Size of each cluster
    int num_clusters;                  // Total number of clusters found
    double computation_time_ms;        // Time taken for computation
    Device device_used;                // Which device was actually used

    ConnectedComponentsResult()
        : num_clusters(0), computation_time_ms(0.0), device_used(Device::CPU) {}
    
    ConnectedComponentsResult(
        std::vector<int>&& labels,
        std::vector<int>&& cluster_sizes,
        int num_clusters,
        double computation_time_ms,
        Device device_used
    ) : labels(std::move(labels)),
        cluster_sizes(std::move(cluster_sizes)),
        num_clusters(num_clusters),
        computation_time_ms(computation_time_ms),
        device_used(device_used) {}
};

// Forward declarations for implementation classes
class GPUMemoryPool;
class ConnectedComponentsKernel;
class FSLCompatibilityValidator;

/**
 * Main GPU Connected Components class
 *
 * Provides high-performance connected components analysis with FSL compatibility.
 * Automatically selects best available device and provides seamless fallback.
 *
 * Usage:
 *   GPUConnectedComponents cc(Device::AUTO);
 *   auto result = cc.compute_components(data, {91, 109, 91}, Connectivity::FACES);
 */
class GPUConnectedComponents {
public:
    /**
     * Initialize GPU connected components processor
     *
     * @param device Preferred device type (AUTO recommended)
     * @param enable_validation Enable FSL compatibility validation (debug mode)
     */
    explicit GPUConnectedComponents(
        Device device = Device::AUTO,
        bool enable_validation = false
    );

    /**
     * Destructor - cleanup GPU resources
     */
    ~GPUConnectedComponents();

    // Disable copy construction/assignment (GPU resources are not copyable)
    GPUConnectedComponents(const GPUConnectedComponents&) = delete;
    GPUConnectedComponents& operator=(const GPUConnectedComponents&) = delete;

    // Enable move construction/assignment
    GPUConnectedComponents(GPUConnectedComponents&& other) noexcept;
    GPUConnectedComponents& operator=(GPUConnectedComponents&& other) noexcept;

    /**
     * Single image connected components analysis
     *
     * FSL-compatible connected components labeling for a single 3D image.
     * Automatically handles memory management and device selection.
     *
     * @param data Flattened 3D image data (must be > 0.5 for inclusion)
     * @param dimensions Image dimensions [x, y, z]
     * @param connectivity Connectivity type (6, 18, or 26)
     * @return Connected components result with labels and cluster sizes
     */
    ConnectedComponentsResult compute_components(
        const std::vector<float>& data,
        const std::vector<int>& dimensions,
        Connectivity connectivity = Connectivity::FACES
    );

    /**
     * Batch processing for TFCE optimization
     *
     * Process multiple thresholded images in a single GPU call.
     * This is the key optimization for TFCE where we need connected
     * components for many thresholds of the same statistical map.
     *
     * @param thresholded_images Vector of flattened binary images
     * @param dimensions Image dimensions [x, y, z] (same for all images)
     * @param connectivity Connectivity type (6, 18, or 26)
     * @return Vector of results, one per input image
     */
    std::vector<ConnectedComponentsResult> compute_components_batch(
        const std::vector<std::vector<float>>& thresholded_images,
        const std::vector<int>& dimensions,
        Connectivity connectivity = Connectivity::FACES
    );

    /**
     * Memory-efficient streaming for large permutation sets
     *
     * Process TFCE for a single statistical map by streaming thresholds
     * through GPU memory. Optimized for minimal memory usage while
     * maintaining maximum performance.
     *
     * @param stat_map Original statistical map (flattened)
     * @param dimensions Image dimensions [x, y, z]
     * @param thresholds Array of threshold values
     * @param num_thresholds Number of thresholds
     * @param tfce_output Pre-allocated output array for TFCE result
     * @param height_power TFCE height exponent (H, typically 2.0)
     * @param extent_power TFCE extent exponent (E, typically 0.5)
     * @param connectivity Connectivity type (6, 18, or 26)
     * @param delta_h Threshold step size (for TFCE integration)
     */
    void process_tfce_stream(
        const float* stat_map,
        const std::vector<int>& dimensions,
        const float* thresholds,
        int num_thresholds,
        float* tfce_output,
        float height_power = 2.0f,
        float extent_power = 0.5f,
        Connectivity connectivity = Connectivity::FACES,
        float delta_h = 0.1f
    );

    /**
     * Get information about current device and capabilities
     */
    std::string get_device_info() const;

    /**
     * Get memory usage statistics
     */
    struct MemoryInfo {
        size_t total_gpu_memory_mb;
        size_t used_gpu_memory_mb;
        size_t pool_size_mb;
        int max_batch_size;
    };
    MemoryInfo get_memory_info() const;

    /**
     * Validate against FSL implementation (debug/testing)
     *
     * @param data Test data
     * @param dimensions Image dimensions
     * @param connectivity Connectivity type
     * @return True if results match FSL within tolerance
     */
    bool validate_against_fsl(
        const std::vector<float>& data,
        const std::vector<int>& dimensions,
        Connectivity connectivity = Connectivity::FACES
    ) const;

private:
    // Private implementation details
    Device device_;
    bool validation_enabled_;
    std::unique_ptr<GPUMemoryPool> memory_pool_;
    std::unique_ptr<ConnectedComponentsKernel> kernel_;
    std::unique_ptr<FSLCompatibilityValidator> validator_;

    // Internal helper methods
    Device select_best_device() const;
    bool initialize_device(Device device);
    void cleanup_device();

    // Core algorithm implementations (device-specific)
    ConnectedComponentsResult compute_components_cpu(
        const std::vector<float>& data,
        const std::vector<int>& dimensions,
        Connectivity connectivity
    );

    ConnectedComponentsResult compute_components_cuda(
        const std::vector<float>& data,
        const std::vector<int>& dimensions,
        Connectivity connectivity
    );

    ConnectedComponentsResult compute_components_metal(
        const std::vector<float>& data,
        const std::vector<int>& dimensions,
        Connectivity connectivity
    );
};

// Metal-optimized connected components implementation
ConnectedComponentsResult metal_optimized_connected_components(
    const std::vector<float>& data,
    const std::vector<int>& dimensions,
    Connectivity connectivity
);

// Utility functions for FSL compatibility testing
namespace fsl_compat {
    /**
     * Generate connectivity offsets (FSL-compatible)
     */
    std::vector<std::vector<int>> get_connectivity_offsets(Connectivity connectivity);

    /**
     * Reference CPU implementation matching FSL exactly
     * (for validation and fallback)
     */
    ConnectedComponentsResult reference_implementation(
        const std::vector<float>& data,
        const std::vector<int>& dimensions,
        Connectivity connectivity
    );
}

// C interface for Python bindings
extern "C" {
    // Opaque handle for C interface (defined in implementation file)
    typedef void* GPUConnectedComponents_t;

    // C API functions
    GPUConnectedComponents_t gpu_cc_create(int device_type, int enable_validation);
    void gpu_cc_destroy(GPUConnectedComponents_t handle);

    int gpu_cc_compute_components(
        GPUConnectedComponents_t handle,
        const float* data,
        int data_size,
        const int* dimensions,
        int connectivity,
        int* labels_out,
        int* cluster_sizes_out,
        int* num_clusters_out
    );

    int gpu_cc_process_tfce_stream(
        GPUConnectedComponents_t handle,
        const float* stat_map,
        const int* dimensions,
        const float* thresholds,
        int num_thresholds,
        float* tfce_output,
        float height_power,
        float extent_power,
        int connectivity,
        float delta_h
    );

    const char* gpu_cc_get_device_info(GPUConnectedComponents_t handle);

    int gpu_cc_validate_against_fsl(
        GPUConnectedComponents_t handle,
        const float* data,
        int data_size,
        const int* dimensions,
        int connectivity
    );
}

} // namespace native
} // namespace accelperm
