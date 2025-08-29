/**
 * FSL-Compatible Reference Implementation
 * 
 * Exact implementation of FSL's connected components algorithm from
 * newimage/newimagefns.h, translated to C++ for validation and fallback.
 * 
 * This serves as:
 * 1. Validation reference for GPU implementations
 * 2. High-performance CPU fallback  
 * 3. Documentation of FSL's exact algorithm
 */

#include "gpu_connected_components.hpp"
#include <algorithm>
#include <numeric>
#include <unordered_map>
#include <chrono>
#include <cmath>

namespace accelperm {
namespace native {
namespace fsl_compat {

// 3D offset structure (matches FSL's offset class)
struct Offset3D {
    int x, y, z;
    Offset3D(int x, int y, int z) : x(x), y(y), z(z) {}
};

// Get FSL-compatible connectivity offsets
std::vector<Offset3D> get_back_connectivity(Connectivity connectivity) {
    std::vector<Offset3D> neighbours;
    
    if (connectivity == Connectivity::FACES) {
        // 6-connectivity: face neighbors only (backward pass)
        neighbours.emplace_back(-1, 0, 0);  // x-1
        neighbours.emplace_back(0, -1, 0);   // y-1
        neighbours.emplace_back(0, 0, -1);   // z-1
    }
    else if (connectivity == Connectivity::ALL) {
        // 26-connectivity: all neighbors (backward pass)
        for (int dz = -1; dz <= 0; dz++) {
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    if (dx == 0 && dy == 0 && dz == 0) continue; // skip center
                    if (dz == 0 && (dx > 0 || (dx == 0 && dy > 0))) continue; // only backward
                    neighbours.emplace_back(dx, dy, dz);
                }
            }
        }
    }
    else if (connectivity == Connectivity::FACES_EDGES) {
        // 18-connectivity: faces + edges (backward pass)
        // Start with 6-connectivity
        neighbours.emplace_back(-1, 0, 0);
        neighbours.emplace_back(0, -1, 0);
        neighbours.emplace_back(0, 0, -1);
        
        // Add edge neighbors (no corners)
        neighbours.emplace_back(-1, -1, 0);
        neighbours.emplace_back(-1, 0, -1);
        neighbours.emplace_back(0, -1, -1);
        neighbours.emplace_back(0, 1, -1);
        neighbours.emplace_back(1, -1, 0);
        neighbours.emplace_back(1, 0, -1);
    }
    
    return neighbours;
}

// Convert connectivity enum to FSL-compatible offsets
std::vector<std::vector<int>> get_connectivity_offsets(Connectivity connectivity) {
    auto offsets_3d = get_back_connectivity(connectivity);
    std::vector<std::vector<int>> result;
    
    for (const auto& offset : offsets_3d) {
        result.push_back({offset.x, offset.y, offset.z});
    }
    
    return result;
}

// Utility functions matching FSL's implementation
class EquivalenceManager {
private:
    std::vector<int> equiv_list_a_;
    std::vector<int> equiv_list_b_;
    
public:
    void add_equivalence(int label1, int label2) {
        // Avoid duplicates (FSL's addpair2set behavior)
        for (size_t i = 0; i < equiv_list_a_.size(); i++) {
            if ((equiv_list_a_[i] == label1 && equiv_list_b_[i] == label2) ||
                (equiv_list_a_[i] == label2 && equiv_list_b_[i] == label1)) {
                return; // Already exists
            }
        }
        equiv_list_a_.push_back(label1);
        equiv_list_b_.push_back(label2);
    }
    
    const std::vector<int>& get_list_a() const { return equiv_list_a_; }
    const std::vector<int>& get_list_b() const { return equiv_list_b_; }
    
    void clear() {
        equiv_list_a_.clear();
        equiv_list_b_.clear();
    }
};

// FSL's get_parent_label function
int get_parent_label(int idx, std::vector<double>& idxmap) {
    while (idxmap[idx] > 0.0) {
        idx = static_cast<int>(std::round(idxmap[idx]));
    }
    return idx;
}

// FSL's nonunique_component_labels function
void nonunique_component_labels(
    const std::vector<float>& vol,
    const std::vector<int>& dimensions,
    std::vector<int>& label_vol,
    EquivalenceManager& equiv_manager,
    Connectivity connectivity
) {
    int nx = dimensions[0], ny = dimensions[1], nz = dimensions[2];
    int total_voxels = nx * ny * nz;
    
    // Initialize label volume
    label_vol.assign(total_voxels, 0);
    equiv_manager.clear();
    
    int label_num = 0;
    auto neighbours = get_back_connectivity(connectivity);
    
    // FSL's scanning order: z, y, x (matches FSL exactly)
    for (int z = 0; z < nz; z++) {
        for (int y = 0; y < ny; y++) {
            for (int x = 0; x < nx; x++) {
                int idx = z * nx * ny + y * nx + x;
                float val = vol[idx];
                
                // FSL eligibility test: val > 0.5
                if (val > 0.5f) {
                    int lval = label_vol[idx];
                    
                    // Check neighbors (backward connectivity only)
                    for (const auto& offset : neighbours) {
                        int xnew = x + offset.x;
                        int ynew = y + offset.y;
                        int znew = z + offset.z;
                        
                        // Bounds checking
                        if (xnew >= 0 && ynew >= 0 && znew >= 0 &&
                            xnew < nx && ynew < ny && znew < nz) {
                            
                            int neigh_idx = znew * nx * ny + ynew * nx + xnew;
                            float neigh_val = vol[neigh_idx];
                            
                            // FSL's binary relation: same rounded value
                            if (static_cast<int>(std::round(neigh_val)) == static_cast<int>(std::round(val))) {
                                int lval2 = label_vol[neigh_idx];
                                
                                if (lval != lval2 && lval2 > 0) {
                                    if (lval != 0) {
                                        equiv_manager.add_equivalence(lval2, lval);
                                    }
                                    label_vol[idx] = lval2;
                                    lval = lval2;
                                }
                            }
                        }
                    }
                    
                    // If no neighbor found, assign new label
                    if (lval == 0) {
                        label_vol[idx] = ++label_num;
                    }
                }
            }
        }
    }
}

// FSL's relabel_components_uniquely function
void relabel_components_uniquely(
    std::vector<int>& label_vol,
    const EquivalenceManager& equiv_manager,
    std::vector<int>& cluster_sizes
) {
    if (label_vol.empty()) return;
    
    int label_num = *std::max_element(label_vol.begin(), label_vol.end());
    if (label_num == 0) {
        cluster_sizes.clear();
        return;
    }
    
    // Create equivalence map (1-indexed like FSL)
    std::vector<double> emap(label_num + 1, -0.2);
    
    const auto& equiv_a = equiv_manager.get_list_a();
    const auto& equiv_b = equiv_manager.get_list_b();
    
    // Build equivalence relationships
    for (size_t n = 0; n < equiv_a.size(); n++) {
        int n1 = equiv_a[n];
        int n2 = equiv_b[n];
        
        // Get parent labels
        int parent1 = get_parent_label(n1, emap);
        int parent2 = get_parent_label(n2, emap);
        
        if (parent1 != parent2) {
            emap[std::max(parent1, parent2)] = std::min(parent1, parent2);
        }
    }
    
    // Assign sequential unique numbers
    int new_label = 1;
    for (int n = 1; n <= label_num; n++) {
        int parent = get_parent_label(n, emap);
        if (parent < n) {
            // Points to another label
            emap[n] = emap[parent];
        } else {
            // New unique label
            emap[n] = -new_label;
            new_label++;
        }
    }
    
    int num_clusters = new_label - 1;
    cluster_sizes.assign(num_clusters + 1, 0); // 1-indexed like FSL
    
    // Relabel the volume and count cluster sizes
    for (int& label : label_vol) {
        if (label > 0) {
            int tmp = static_cast<int>(-emap[label]);
            label = tmp;
            cluster_sizes[tmp]++;
        }
    }
}

// Main reference implementation matching FSL exactly
ConnectedComponentsResult reference_implementation(
    const std::vector<float>& data,
    const std::vector<int>& dimensions,
    Connectivity connectivity
) {
    auto start_time = std::chrono::high_resolution_clock::now();
    
    ConnectedComponentsResult result;
    result.device_used = Device::CPU;
    
    // Validate input
    if (dimensions.size() != 3) {
        result.num_clusters = 0;
        return result;
    }
    
    int total_voxels = dimensions[0] * dimensions[1] * dimensions[2];
    if (static_cast<int>(data.size()) != total_voxels) {
        result.num_clusters = 0;
        return result;
    }
    
    // Run FSL's two-phase algorithm
    EquivalenceManager equiv_manager;
    
    // Phase 1: Initial labeling with equivalence tracking
    nonunique_component_labels(data, dimensions, result.labels, equiv_manager, connectivity);
    
    // Phase 2: Resolve equivalences and compute cluster sizes  
    relabel_components_uniquely(result.labels, equiv_manager, result.cluster_sizes);
    
    result.num_clusters = static_cast<int>(result.cluster_sizes.size()) - 1; // Exclude index 0
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
    result.computation_time_ms = duration.count() / 1000.0;
    
    return result;
}

} // namespace fsl_compat

// CPU implementation using FSL reference
ConnectedComponentsResult GPUConnectedComponents::compute_components_cpu(
    const std::vector<float>& data,
    const std::vector<int>& dimensions,
    Connectivity connectivity
) {
    return fsl_compat::reference_implementation(data, dimensions, connectivity);
}

} // namespace native
} // namespace accelperm