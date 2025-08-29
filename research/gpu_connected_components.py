"""Research and benchmark GPU-accelerated connected components algorithms.

This module explores different GPU-accelerated approaches for connected components
labeling, which is the bottleneck in TFCE processing.
"""

import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


class GPUConnectedComponents:
    """GPU-accelerated connected components implementation."""

    def __init__(self, device: str = "auto"):
        """Initialize with device selection."""
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")

    def torch_connected_components_2d(
        self, binary_mask: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        """
        GPU-accelerated 2D connected components using torch operations.

        Uses iterative dilation approach - not optimal but GPU-accelerated.
        """
        if binary_mask.dim() != 2:
            raise ValueError("Input must be 2D")

        binary_mask = binary_mask.to(self.device)
        labels = torch.zeros_like(binary_mask, dtype=torch.int32)

        # Find connected components using flood-fill approach
        component_id = 1
        visited = torch.zeros_like(binary_mask, dtype=torch.bool)

        # Get all foreground pixels
        foreground = binary_mask > 0

        while True:
            # Find next unvisited foreground pixel
            unvisited_fg = foreground & (~visited)
            if not unvisited_fg.any():
                break

            # Get first unvisited pixel as seed
            seed_idx = torch.nonzero(unvisited_fg)[0]
            seed_y, seed_x = seed_idx[0].item(), seed_idx[1].item()

            # Flood fill from seed
            component_mask = self._flood_fill_gpu(binary_mask, seed_y, seed_x, visited)
            labels[component_mask] = component_id
            visited |= component_mask
            component_id += 1

        return labels, component_id - 1

    def _flood_fill_gpu(
        self,
        binary_mask: torch.Tensor,
        start_y: int,
        start_x: int,
        visited: torch.Tensor,
    ) -> torch.Tensor:
        """GPU-accelerated flood fill using iterative dilation."""
        h, w = binary_mask.shape
        component_mask = torch.zeros_like(binary_mask, dtype=torch.bool)

        # Start with seed pixel
        component_mask[start_y, start_x] = True

        # Iterative dilation until convergence
        kernel = (
            torch.tensor(
                [[0, 1, 0], [1, 1, 1], [0, 1, 0]],
                dtype=torch.float32,
                device=self.device,
            )
            .unsqueeze(0)
            .unsqueeze(0)
        )

        prev_sum = 0
        max_iterations = h + w  # Upper bound on iterations needed

        for _ in range(max_iterations):
            # Dilate current component
            component_float = component_mask.float().unsqueeze(0).unsqueeze(0)
            dilated = F.conv2d(component_float, kernel, padding=1)
            dilated = (dilated > 0).squeeze()

            # Constrain to foreground and unvisited pixels
            component_mask = dilated & binary_mask & (~visited)

            # Check convergence
            current_sum = component_mask.sum().item()
            if current_sum == prev_sum:
                break
            prev_sum = current_sum

        return component_mask

    def torch_connected_components_3d(
        self, binary_mask: torch.Tensor, connectivity: int = 6
    ) -> tuple[torch.Tensor, int]:
        """
        GPU-accelerated 3D connected components.

        Args:
            binary_mask: 3D boolean tensor
            connectivity: 6, 18, or 26 connectivity
        """
        if binary_mask.dim() != 3:
            raise ValueError("Input must be 3D")

        binary_mask = binary_mask.to(self.device)

        # Create connectivity kernel
        if connectivity == 6:
            # 6-connectivity (face neighbors)
            kernel = torch.zeros((3, 3, 3), device=self.device)
            kernel[1, 1, 0] = kernel[1, 1, 2] = 1  # z neighbors
            kernel[1, 0, 1] = kernel[1, 2, 1] = 1  # y neighbors
            kernel[0, 1, 1] = kernel[2, 1, 1] = 1  # x neighbors
            kernel[1, 1, 1] = 1  # center
        elif connectivity == 26:
            # 26-connectivity (all neighbors)
            kernel = torch.ones((3, 3, 3), device=self.device)
        else:
            # 18-connectivity (face + edge neighbors)
            kernel = torch.ones((3, 3, 3), device=self.device)
            # Remove corner connections
            kernel[0, 0, 0] = kernel[0, 0, 2] = kernel[0, 2, 0] = kernel[0, 2, 2] = 0
            kernel[2, 0, 0] = kernel[2, 0, 2] = kernel[2, 2, 0] = kernel[2, 2, 2] = 0

        return self._connected_components_3d_with_kernel(binary_mask, kernel)

    def _connected_components_3d_with_kernel(
        self, binary_mask: torch.Tensor, kernel: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        """3D connected components using specified kernel."""
        labels = torch.zeros_like(binary_mask, dtype=torch.int32)
        visited = torch.zeros_like(binary_mask, dtype=torch.bool)
        component_id = 1

        # Reshape kernel for 3D convolution
        kernel = kernel.float().unsqueeze(0).unsqueeze(0)  # Add batch and channel dims

        foreground = binary_mask > 0

        while True:
            unvisited_fg = foreground & (~visited)
            if not unvisited_fg.any():
                break

            # Get first unvisited pixel
            seed_idx = torch.nonzero(unvisited_fg)[0]

            # Flood fill from seed using 3D dilation
            component_mask = self._flood_fill_3d_gpu(
                binary_mask, seed_idx, kernel, visited
            )
            labels[component_mask] = component_id
            visited |= component_mask
            component_id += 1

        return labels, component_id - 1

    def _flood_fill_3d_gpu(
        self,
        binary_mask: torch.Tensor,
        seed_idx: torch.Tensor,
        kernel: torch.Tensor,
        visited: torch.Tensor,
    ) -> torch.Tensor:
        """3D flood fill using iterative dilation."""
        d, h, w = binary_mask.shape
        component_mask = torch.zeros_like(binary_mask, dtype=torch.bool)

        # Start with seed
        component_mask[seed_idx[0], seed_idx[1], seed_idx[2]] = True

        prev_sum = 0
        max_iterations = d + h + w

        for _ in range(max_iterations):
            # 3D convolution for dilation
            component_float = component_mask.float().unsqueeze(0).unsqueeze(0)
            dilated = F.conv3d(component_float, kernel, padding=1)
            dilated = (dilated > 0).squeeze()

            # Constrain to foreground and unvisited
            component_mask = dilated & binary_mask & (~visited)

            # Check convergence
            current_sum = component_mask.sum().item()
            if current_sum == prev_sum:
                break
            prev_sum = current_sum

        return component_mask


def benchmark_connected_components():
    """Benchmark different connected components implementations."""
    print("=== CONNECTED COMPONENTS BENCHMARK ===\n")

    # Test sizes (realistic for TFCE)
    test_cases = [
        {"name": "Small 2D", "shape": (100, 100), "is_3d": False},
        {"name": "Medium 2D", "shape": (300, 300), "is_3d": False},
        {"name": "Small 3D", "shape": (30, 36, 30), "is_3d": True},
        {"name": "Medium 3D", "shape": (40, 48, 40), "is_3d": True},
    ]

    gpu_cc = GPUConnectedComponents()

    for case in test_cases:
        shape = case["shape"]
        is_3d = case["is_3d"]

        print(f"\n{case['name']}: {shape}")
        print("-" * 40)

        # Create test data with clusters
        np.random.seed(42)
        if is_3d:
            binary_data = np.random.random(shape) > 0.7  # 30% foreground
        else:
            binary_data = np.random.random(shape) > 0.8  # 20% foreground

        binary_tensor = torch.from_numpy(binary_data)

        print(f"Foreground pixels: {binary_data.sum():,}")

        # CPU baseline (scipy)
        if not is_3d:  # Only test 2D for scipy comparison
            from scipy import ndimage

            start = time.perf_counter()
            cpu_labels, cpu_n_components = ndimage.label(binary_data)
            cpu_time = time.perf_counter() - start

            print(f"CPU (scipy): {cpu_time:.4f}s, {cpu_n_components} components")

        # GPU implementation
        try:
            start = time.perf_counter()
            if is_3d:
                gpu_labels, gpu_n_components = gpu_cc.torch_connected_components_3d(
                    binary_tensor, connectivity=6
                )
            else:
                gpu_labels, gpu_n_components = gpu_cc.torch_connected_components_2d(
                    binary_tensor
                )
            gpu_time = time.perf_counter() - start

            print(f"GPU (torch): {gpu_time:.4f}s, {gpu_n_components} components")

            if not is_3d and "cpu_time" in locals():
                speedup = cpu_time / gpu_time
                print(f"GPU Speedup: {speedup:.2f}x")

        except Exception as e:
            print(f"GPU implementation failed: {e}")

        # Check if it's worth it for TFCE
        if "gpu_time" in locals():
            estimated_100_perms = gpu_time * 100
            print(f"Est. 100 permutations: {estimated_100_perms:.1f}s")

            if estimated_100_perms > 10:
                print("⚠️ Still too slow for practical use")
            else:
                print("✅ Potentially viable for TFCE optimization")


def test_alternative_approaches():
    """Test alternative GPU-accelerated approaches."""
    print("\n=== ALTERNATIVE GPU APPROACHES ===\n")

    # Test 1: Union-Find on GPU
    print("1. UNION-FIND APPROACH:")
    print("   - Could implement union-find with GPU parallelization")
    print("   - Complex to implement efficiently on GPU")
    print("   - May not be worth the complexity")

    # Test 2: Morphological operations
    print("\n2. MORPHOLOGICAL OPERATIONS:")
    print("   - Use repeated dilation/erosion cycles")
    print("   - Already available in PyTorch")
    print("   - May be more GPU-friendly")

    # Test 3: Approximate methods
    print("\n3. APPROXIMATE METHODS:")
    print("   - Use larger kernels for faster approximation")
    print("   - Trade accuracy for speed")
    print("   - Need to validate statistical impact")

    # Test 4: Hybrid CPU-GPU
    print("\n4. HYBRID APPROACH:")
    print("   - Keep statistical computations on GPU")
    print("   - Do connected components on CPU in parallel")
    print("   - Best of both worlds?")


def research_existing_libraries():
    """Research existing GPU connected components libraries."""
    print("\n=== EXISTING GPU LIBRARIES RESEARCH ===\n")

    libraries = [
        {
            "name": "cuCIM (RAPIDS)",
            "description": "GPU-accelerated connected components",
            "pros": [
                "Purpose-built for this",
                "NVIDIA optimized",
                "Scikit-image compatible",
            ],
            "cons": ["CUDA only", "Additional dependency", "May not support MPS"],
        },
        {
            "name": "OpenCV GPU",
            "description": "cv2.connectedComponents with GPU support",
            "pros": ["Mature implementation", "Well-tested", "Good performance"],
            "cons": ["Complex build", "CUDA only", "2D only"],
        },
        {
            "name": "PyTorch Custom",
            "description": "Custom implementation using PyTorch primitives",
            "pros": ["Cross-platform", "MPS + CUDA", "No extra deps"],
            "cons": ["More complex", "May be slower", "Need to implement"],
        },
        {
            "name": "Numba CUDA",
            "description": "Custom CUDA kernels with Numba",
            "pros": ["Highly optimized", "Full control"],
            "cons": ["CUDA only", "Complex development", "Maintenance burden"],
        },
    ]

    for lib in libraries:
        print(f"{lib['name']}:")
        print(f"  Description: {lib['description']}")
        print(f"  Pros: {', '.join(lib['pros'])}")
        print(f"  Cons: {', '.join(lib['cons'])}")
        print()


if __name__ == "__main__":
    print("GPU Connected Components Research\n")

    # Check GPU availability
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"MPS available: {torch.backends.mps.is_available()}")

    if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        print("❌ No GPU available - running CPU-only analysis")

    # Run benchmarks
    benchmark_connected_components()

    # Research alternatives
    test_alternative_approaches()
    research_existing_libraries()

    print("\n=== RECOMMENDATIONS ===")
    print("1. Try cuCIM if CUDA available (best performance)")
    print("2. Implement PyTorch-based solution for cross-platform")
    print("3. Consider hybrid CPU-parallel + GPU approach")
    print("4. Validate statistical accuracy of any approximations")
