/**
 * Device Manager Implementation
 * 
 * Handles device detection, capability queries, and device selection
 * for optimal performance across different GPU architectures.
 */

#include "gpu_connected_components.hpp"
#include "config.h"
#include <iostream>
#include <sstream>

#ifdef HAVE_CUDA
#include <cuda_runtime.h>
#include <cublas_v2.h>
#endif

#ifdef HAVE_METAL
// Metal headers would go here for macOS
// #include <Metal/Metal.h>
// #include <MetalPerformanceShaders/MetalPerformanceShaders.h>
#endif

namespace accelperm {
namespace native {

struct DeviceCapabilities {
    bool available = false;
    std::string name = "Unknown";
    size_t memory_mb = 0;
    int compute_capability_major = 0;
    int compute_capability_minor = 0;
    int max_threads_per_block = 0;
    int max_blocks_per_sm = 0;
    int sm_count = 0;
};

class DeviceManager {
public:
    static DeviceManager& instance() {
        static DeviceManager manager;
        return manager;
    }
    
    bool is_device_available(Device device) {
        switch (device) {
            case Device::CPU:
                return true; // CPU always available
            case Device::CUDA:
                return get_cuda_capabilities().available;
            case Device::METAL:
                return get_metal_capabilities().available;
            case Device::AUTO:
                return true; // AUTO always "available" (falls back to CPU)
        }
        return false;
    }
    
    DeviceCapabilities get_device_capabilities(Device device) {
        switch (device) {
            case Device::CPU:
                return get_cpu_capabilities();
            case Device::CUDA:
                return get_cuda_capabilities();
            case Device::METAL:
                return get_metal_capabilities();
            case Device::AUTO:
                return get_best_device_capabilities();
        }
        return DeviceCapabilities{};
    }
    
    Device select_best_device() {
        // Priority: CUDA > Metal > CPU
        if (get_cuda_capabilities().available) {
            return Device::CUDA;
        }
        if (get_metal_capabilities().available) {
            return Device::METAL;
        }
        return Device::CPU;
    }
    
    std::string get_device_info_string(Device device) {
        auto caps = get_device_capabilities(device);
        std::ostringstream oss;
        
        oss << "Device: " << device_name(device) << "\n";
        oss << "  Available: " << (caps.available ? "Yes" : "No") << "\n";
        if (caps.available) {
            oss << "  Name: " << caps.name << "\n";
            oss << "  Memory: " << caps.memory_mb << " MB\n";
            if (device == Device::CUDA) {
                oss << "  Compute Capability: " << caps.compute_capability_major 
                    << "." << caps.compute_capability_minor << "\n";
                oss << "  Max Threads/Block: " << caps.max_threads_per_block << "\n";
                oss << "  SM Count: " << caps.sm_count << "\n";
            }
        }
        
        return oss.str();
    }

private:
    DeviceManager() = default;
    
    DeviceCapabilities get_cpu_capabilities() {
        DeviceCapabilities caps;
        caps.available = true;
        caps.name = "CPU";
        caps.memory_mb = 8192; // Assume reasonable amount
        return caps;
    }
    
    DeviceCapabilities get_cuda_capabilities() {
        DeviceCapabilities caps;
        
#ifdef HAVE_CUDA
        int device_count = 0;
        cudaError_t error = cudaGetDeviceCount(&device_count);
        
        if (error == cudaSuccess && device_count > 0) {
            caps.available = true;
            
            // Get properties for first device
            cudaDeviceProp prop;
            error = cudaGetDeviceProperties(&prop, 0);
            if (error == cudaSuccess) {
                caps.name = prop.name;
                caps.memory_mb = prop.totalGlobalMem / (1024 * 1024);
                caps.compute_capability_major = prop.major;
                caps.compute_capability_minor = prop.minor;
                caps.max_threads_per_block = prop.maxThreadsPerBlock;
                caps.sm_count = prop.multiProcessorCount;
            }
        }
#endif
        
        return caps;
    }
    
    DeviceCapabilities get_metal_capabilities() {
        DeviceCapabilities caps;
        
#ifdef HAVE_METAL
        // TODO: Implement Metal device detection
        // This would use Metal API to detect and query GPU capabilities
        caps.available = GPU_CC_PLATFORM_MACOS; // Assume available on macOS
        caps.name = "Apple GPU";
        caps.memory_mb = 8192; // Conservative estimate
#endif
        
        return caps;
    }
    
    DeviceCapabilities get_best_device_capabilities() {
        Device best = select_best_device();
        return get_device_capabilities(best);
    }
    
    const char* device_name(Device device) {
        switch (device) {
            case Device::AUTO: return "AUTO";
            case Device::CUDA: return "CUDA";
            case Device::METAL: return "Metal";
            case Device::CPU: return "CPU";
        }
        return "Unknown";
    }
};

// Global device manager functions
bool is_device_available(Device device) {
    return DeviceManager::instance().is_device_available(device);
}

Device select_best_device() {
    return DeviceManager::instance().select_best_device();
}

std::string get_device_info_string(Device device) {
    return DeviceManager::instance().get_device_info_string(device);
}

size_t get_device_memory_mb(Device device) {
    auto caps = DeviceManager::instance().get_device_capabilities(device);
    return caps.memory_mb;
}

int get_cuda_compute_capability(int* major, int* minor) {
    auto caps = DeviceManager::instance().get_device_capabilities(Device::CUDA);
    if (caps.available && major && minor) {
        *major = caps.compute_capability_major;
        *minor = caps.compute_capability_minor;
        return 1;
    }
    return 0;
}

} // namespace native
} // namespace accelperm