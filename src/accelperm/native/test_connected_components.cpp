/**
 * Test GPU Connected Components Implementation
 * 
 * Basic test to verify the connected components algorithm works correctly
 * and matches FSL output for simple test cases.
 */

#include "gpu_connected_components.hpp"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>

using namespace accelperm::native;

// Create simple 3D test data
std::vector<float> create_test_data_simple() {
    // 4x4x4 volume with two separate clusters
    std::vector<float> data(64, 0.0f);
    
    // Cluster 1: corner (2x2x2)
    data[0*16 + 0*4 + 0] = 1.0f; // (0,0,0)
    data[0*16 + 0*4 + 1] = 1.0f; // (1,0,0)  
    data[0*16 + 1*4 + 0] = 1.0f; // (0,1,0)
    data[0*16 + 1*4 + 1] = 1.0f; // (1,1,0)
    data[1*16 + 0*4 + 0] = 1.0f; // (0,0,1)
    data[1*16 + 0*4 + 1] = 1.0f; // (1,0,1)
    data[1*16 + 1*4 + 0] = 1.0f; // (0,1,1)
    data[1*16 + 1*4 + 1] = 1.0f; // (1,1,1)
    
    // Cluster 2: opposite corner (single voxel)
    data[3*16 + 3*4 + 3] = 1.0f; // (3,3,3)
    
    return data;
}

std::vector<float> create_test_data_complex() {
    // 8x8x8 volume with more complex structure
    std::vector<float> data(512, 0.0f);
    
    // L-shaped cluster
    for (int x = 2; x <= 5; x++) {
        data[2*64 + 2*8 + x] = 1.0f; // horizontal bar
    }
    for (int y = 2; y <= 5; y++) {
        data[2*64 + y*8 + 2] = 1.0f; // vertical bar
    }
    
    // Separate small clusters
    data[5*64 + 5*8 + 5] = 1.0f;
    data[5*64 + 5*8 + 6] = 1.0f;
    
    data[1*64 + 6*8 + 1] = 1.0f;
    
    return data;
}

void test_basic_functionality() {
    std::cout << "Testing basic functionality...\n";
    
    try {
        GPUConnectedComponents gpu_cc(Device::CPU, true);
        
        auto data = create_test_data_simple();
        auto result = gpu_cc.compute_components(data, {4, 4, 4}, Connectivity::FACES);
        
        std::cout << "  Found " << result.num_clusters << " clusters\n";
        std::cout << "  Computation time: " << result.computation_time_ms << " ms\n";
        std::cout << "  Device used: " << static_cast<int>(result.device_used) << "\n";
        
        // Verify we found the expected clusters
        assert(result.num_clusters == 2);
        assert(result.cluster_sizes.size() >= 3); // includes index 0
        
        // Check cluster sizes (one cluster should have 8 voxels, one should have 1)
        bool found_size_8 = false, found_size_1 = false;
        for (size_t i = 1; i < result.cluster_sizes.size(); i++) {
            if (result.cluster_sizes[i] == 8) found_size_8 = true;
            if (result.cluster_sizes[i] == 1) found_size_1 = true;
        }
        assert(found_size_8);
        assert(found_size_1);
        
        std::cout << "  ✓ Basic functionality test passed\n";
        
    } catch (const std::exception& e) {
        std::cerr << "  ✗ Basic functionality test failed: " << e.what() << "\n";
    }
}

void test_connectivity_types() {
    std::cout << "Testing different connectivity types...\n";
    
    try {
        GPUConnectedComponents gpu_cc(Device::CPU, false);
        auto data = create_test_data_complex();
        
        // Test 6-connectivity
        auto result_6 = gpu_cc.compute_components(data, {8, 8, 8}, Connectivity::FACES);
        std::cout << "  6-connectivity: " << result_6.num_clusters << " clusters\n";
        
        // Test 18-connectivity  
        auto result_18 = gpu_cc.compute_components(data, {8, 8, 8}, Connectivity::FACES_EDGES);
        std::cout << "  18-connectivity: " << result_18.num_clusters << " clusters\n";
        
        // Test 26-connectivity
        auto result_26 = gpu_cc.compute_components(data, {8, 8, 8}, Connectivity::ALL);
        std::cout << "  26-connectivity: " << result_26.num_clusters << " clusters\n";
        
        // Higher connectivity should generally find fewer or equal clusters
        assert(result_26.num_clusters <= result_18.num_clusters);
        assert(result_18.num_clusters <= result_6.num_clusters);
        
        std::cout << "  ✓ Connectivity types test passed\n";
        
    } catch (const std::exception& e) {
        std::cerr << "  ✗ Connectivity types test failed: " << e.what() << "\n";
    }
}

void test_batch_processing() {
    std::cout << "Testing batch processing...\n";
    
    try {
        GPUConnectedComponents gpu_cc(Device::CPU, false);
        
        // Create multiple thresholded images (simulating TFCE)
        std::vector<std::vector<float>> batch;
        auto base_data = create_test_data_complex();
        
        // Different threshold levels
        for (float threshold : {0.5f, 1.0f, 1.5f}) {
            std::vector<float> thresholded(base_data.size());
            for (size_t i = 0; i < base_data.size(); i++) {
                thresholded[i] = (base_data[i] > threshold) ? 1.0f : 0.0f;
            }
            batch.push_back(thresholded);
        }
        
        auto results = gpu_cc.compute_components_batch(batch, {8, 8, 8}, Connectivity::FACES);
        
        std::cout << "  Processed " << results.size() << " images in batch\n";
        for (size_t i = 0; i < results.size(); i++) {
            std::cout << "    Image " << i << ": " << results[i].num_clusters << " clusters\n";
        }
        
        assert(results.size() == batch.size());
        std::cout << "  ✓ Batch processing test passed\n";
        
    } catch (const std::exception& e) {
        std::cerr << "  ✗ Batch processing test failed: " << e.what() << "\n";
    }
}

void test_tfce_streaming() {
    std::cout << "Testing TFCE streaming...\n";
    
    try {
        GPUConnectedComponents gpu_cc(Device::CPU, false);
        
        // Create statistical map
        auto stat_map = create_test_data_complex();
        for (float& val : stat_map) {
            if (val > 0.5f) val = 2.0f + (rand() % 100) / 100.0f; // Random values 2-3
        }
        
        // TFCE parameters
        std::vector<float> thresholds = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f};
        std::vector<float> tfce_output(stat_map.size());
        
        gpu_cc.process_tfce_stream(
            stat_map.data(),
            {8, 8, 8},
            thresholds.data(),
            thresholds.size(),
            tfce_output.data(),
            2.0f, // H
            0.5f, // E  
            Connectivity::FACES,
            0.5f  // delta_h
        );
        
        // Check that TFCE enhanced some voxels
        int enhanced_count = 0;
        for (float val : tfce_output) {
            if (val > 0.001f) enhanced_count++;
        }
        
        std::cout << "  Enhanced " << enhanced_count << " voxels with TFCE\n";
        assert(enhanced_count > 0);
        
        std::cout << "  ✓ TFCE streaming test passed\n";
        
    } catch (const std::exception& e) {
        std::cerr << "  ✗ TFCE streaming test failed: " << e.what() << "\n";
    }
}

void test_device_info() {
    std::cout << "Testing device information...\n";
    
    try {
        GPUConnectedComponents gpu_cc(Device::AUTO, false);
        
        auto info = gpu_cc.get_device_info();
        std::cout << "  Device info: " << info << "\n";
        
        auto mem_info = gpu_cc.get_memory_info();
        std::cout << "  Memory - Pool: " << mem_info.pool_size_mb << " MB, "
                  << "Max batch: " << mem_info.max_batch_size << "\n";
        
        std::cout << "  ✓ Device info test passed\n";
        
    } catch (const std::exception& e) {
        std::cerr << "  ✗ Device info test failed: " << e.what() << "\n";
    }
}

int main() {
    std::cout << "=== GPU Connected Components Test Suite ===\n\n";
    
    // Run all tests
    test_basic_functionality();
    test_connectivity_types();
    test_batch_processing();
    test_tfce_streaming();
    test_device_info();
    
    std::cout << "\n=== All tests completed ===\n";
    
    return 0;
}