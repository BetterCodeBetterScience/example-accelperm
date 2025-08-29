"""Memory transfer performance profiling."""

import time

import numpy as np
import torch


def main():
    print("=== MEMORY TRANSFER PROFILING ===\n")

    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        print("❌ No GPU available for memory transfer profiling")
        return

    device = "mps" if torch.backends.mps.is_available() else "cuda"
    print(f"Using device: {device}")

    # Test data sizes (realistic neuroimaging)
    test_sizes = [
        {"name": "Small", "voxels": 10000, "subjects": 20},
        {"name": "Medium", "voxels": 125000, "subjects": 20},
        {"name": "Large", "voxels": 250000, "subjects": 50},
    ]

    for test in test_sizes:
        n_voxels = test["voxels"]
        n_subjects = test["subjects"]

        print(f"\n{test['name']} Dataset: {n_voxels:,} voxels × {n_subjects} subjects")
        print("-" * 50)

        # Create test data
        Y = np.random.randn(n_voxels, n_subjects).astype(np.float32)
        X = np.random.randn(n_subjects, 2).astype(np.float32)

        data_size_mb = (Y.nbytes + X.nbytes) / 1024**2
        print(f"Data size: {data_size_mb:.1f} MB")

        # 1. CPU to GPU transfer
        start = time.perf_counter()
        Y_gpu = torch.from_numpy(Y).to(device)
        X_gpu = torch.from_numpy(X).to(device)
        cpu_to_gpu_time = time.perf_counter() - start

        # 2. GPU computation
        start = time.perf_counter()
        XtX = torch.mm(X_gpu.T, X_gpu)
        XtY = torch.mm(X_gpu.T, Y_gpu.T)
        gpu_compute_time = time.perf_counter() - start

        # 3. GPU to CPU transfer
        start = time.perf_counter()
        result_cpu = XtY.cpu().numpy()
        gpu_to_cpu_time = time.perf_counter() - start

        total_transfer = cpu_to_gpu_time + gpu_to_cpu_time
        transfer_overhead = total_transfer / gpu_compute_time

        print(
            f"CPU → GPU: {cpu_to_gpu_time:.4f}s ({data_size_mb/cpu_to_gpu_time:.0f} MB/s)"
        )
        print(f"GPU compute: {gpu_compute_time:.4f}s")
        print(f"GPU → CPU: {gpu_to_cpu_time:.4f}s")
        print(f"Transfer overhead: {transfer_overhead:.1f}x compute time")

        # Permutation loop analysis
        n_permutations = 100
        estimated_transfers = total_transfer * n_permutations
        estimated_compute = gpu_compute_time * n_permutations

        print(f"\nFor {n_permutations} permutations:")
        print(f"Transfer time: {estimated_transfers:.1f}s")
        print(f"Compute time: {estimated_compute:.1f}s")
        print(
            f"Transfer dominates: {'Yes' if estimated_transfers > estimated_compute else 'No'}"
        )

        # Clean up GPU memory
        del Y_gpu, X_gpu, XtX, XtY
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    print("\n" + "=" * 50)
    print("MEMORY TRANSFER ANALYSIS:")
    print("1. Transfer overhead varies significantly with data size")
    print("2. For permutation testing, transfers should be minimized")
    print("3. Keep data GPU-resident during permutation loops")
    print("4. Only transfer final results back to CPU")


if __name__ == "__main__":
    main()
