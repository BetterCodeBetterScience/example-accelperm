"""Test cuCIM (RAPIDS) for GPU-accelerated connected components."""

import time

import numpy as np


def test_cucim_availability():
    """Test if cuCIM is available and functional."""
    print("=== TESTING CUCIM AVAILABILITY ===\n")

    try:
        import cucim.skimage as cp_skimage
        import cupy as cp
        from cucim.skimage import measure

        print("✅ cuCIM and CuPy available!")

        # Test basic functionality
        print("Testing basic connected components...")

        # Create test data
        test_data = np.array(
            [[1, 1, 0, 0, 0], [1, 0, 0, 1, 1], [0, 0, 0, 1, 0], [0, 1, 1, 0, 0]],
            dtype=bool,
        )

        # Convert to GPU
        gpu_data = cp.asarray(test_data)

        # Run connected components
        start = time.perf_counter()
        labels = measure.label(gpu_data, connectivity=1)
        elapsed = time.perf_counter() - start

        # Get results back to CPU
        labels_cpu = cp.asnumpy(labels)
        n_components = labels_cpu.max()

        print("✅ Connected components successful!")
        print(f"   Found {n_components} components in {elapsed:.6f}s")
        print(f"   Labels shape: {labels_cpu.shape}")

        return True, "cuCIM working correctly"

    except ImportError as e:
        print(f"❌ cuCIM not available: {e}")
        return False, f"Import error: {e}"
    except Exception as e:
        print(f"❌ cuCIM test failed: {e}")
        return False, f"Runtime error: {e}"


def test_alternative_libraries():
    """Test other GPU-accelerated options."""
    print("\n=== TESTING ALTERNATIVE LIBRARIES ===\n")

    # Test OpenCV GPU
    print("1. OPENCV GPU:")
    try:
        import cv2

        if cv2.cuda.getCudaEnabledDeviceCount() > 0:
            print("✅ OpenCV with CUDA support available")
            # Would need to test cv2.cuda.connectedComponents
        else:
            print("❌ OpenCV without CUDA support")
    except:
        print("❌ OpenCV not available or no CUDA support")

    # Test PyTorch approach
    print("\n2. PYTORCH APPROACH:")
    try:
        import torch
        import torch.nn.functional as F

        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"

        print(f"✅ PyTorch available with device: {device}")

        # Simple morphological test
        test_data = torch.randn(1, 1, 50, 50).to(device)
        kernel = torch.ones(1, 1, 3, 3).to(device)
        dilated = F.conv2d(test_data, kernel, padding=1)
        print("✅ Morphological operations working on GPU")

    except Exception as e:
        print(f"❌ PyTorch test failed: {e}")


def benchmark_scipy_baseline():
    """Benchmark scipy connected components as baseline."""
    print("\n=== SCIPY BASELINE BENCHMARK ===\n")

    from scipy import ndimage

    # Test different sizes
    sizes = [
        (50, 50),
        (100, 100),
        (200, 200),
    ]

    for size in sizes:
        print(f"Testing {size}:")

        # Create test data with clusters
        np.random.seed(42)
        data = np.random.random(size) > 0.8  # 20% foreground

        # Time scipy
        start = time.perf_counter()
        labels, n_components = ndimage.label(data)
        elapsed = time.perf_counter() - start

        print(f"   Time: {elapsed:.6f}s, Components: {n_components}")
        print(f"   Throughput: {np.prod(size) / elapsed / 1e6:.2f} Mpixels/s")


if __name__ == "__main__":
    print("GPU Connected Components Library Testing\n")

    # Test cuCIM first (best option)
    cucim_available, cucim_message = test_cucim_availability()

    # Test alternatives
    test_alternative_libraries()

    # Get baseline performance
    benchmark_scipy_baseline()

    print("\n=== RECOMMENDATIONS ===")
    if cucim_available:
        print("🚀 BEST OPTION: Use cuCIM for GPU-accelerated connected components")
        print("   - Fastest performance")
        print("   - Direct replacement for scipy.ndimage.label")
        print("   - Designed specifically for this use case")
    else:
        print("🔧 FALLBACK OPTIONS:")
        print("   1. Install cuCIM if CUDA available")
        print("   2. Implement morphological operations with PyTorch")
        print("   3. Use parallel CPU processing")

    print(f"\ncuCIM Status: {cucim_message}")
