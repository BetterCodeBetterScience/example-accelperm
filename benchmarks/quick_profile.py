"""Quick performance profiling to identify bottlenecks."""

import time

import numpy as np
import torch

from accelperm.backends.cpu import CPUBackend
from accelperm.backends.gpu_optimized import GPUOptimizedBackend
from accelperm.core.tfce import TFCEProcessor


def profile_single_component(name, func, *args, **kwargs):
    """Profile a single component and return timing."""
    start = time.perf_counter()
    result = func(*args, **kwargs)
    elapsed = time.perf_counter() - start
    print(f"{name}: {elapsed:.4f}s")
    return elapsed, result


def main():
    print("=== ACCELPERM PERFORMANCE PROFILING ===\n")

    # Test data - realistic neuroimaging dimensions
    n_voxels = 125000  # Typical brain mask
    n_subjects = 20

    np.random.seed(42)
    Y = np.random.randn(n_voxels, n_subjects).astype(np.float32)
    X = np.column_stack(
        [
            np.ones(n_subjects),
            np.concatenate([np.ones(n_subjects // 2), np.zeros(n_subjects // 2)]),
        ]
    ).astype(np.float32)
    contrasts = np.array([[0, 1]], dtype=np.float32)

    print(f"Dataset: {n_voxels} voxels, {n_subjects} subjects")
    print("=" * 50)

    # 1. CPU Backend GLM
    print("\n1. CPU BACKEND TESTING:")
    cpu_backend = CPUBackend()
    cpu_time, cpu_result = profile_single_component(
        "CPU GLM (single)", cpu_backend.compute_glm, Y, X, contrasts
    )

    # 2. GPU Backend GLM (if available)
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        print("\n2. GPU BACKEND TESTING:")
        gpu_backend = GPUOptimizedBackend()
        gpu_time, gpu_result = profile_single_component(
            "GPU GLM (single)", gpu_backend.compute_glm, Y, X, contrasts
        )

        print(f"GPU Speedup: {cpu_time/gpu_time:.2f}x")

    # 3. TFCE Processing (CRITICAL BOTTLENECK)
    print("\n3. TFCE PROCESSING (SUSPECTED BOTTLENECK):")

    # Create smaller 3D test for TFCE
    small_shape = (30, 36, 30)  # Smaller for quick test
    small_n_voxels = np.prod(small_shape)
    t_stats_small = np.random.randn(small_n_voxels).astype(np.float32)
    t_stats_small[np.random.choice(small_n_voxels, 100)] += 4.0  # Add signal

    tfce_processor = TFCEProcessor()
    tfce_time, tfce_result = profile_single_component(
        "TFCE Enhancement (small)", tfce_processor.enhance, t_stats_small, small_shape
    )

    # Extrapolate to realistic brain size
    brain_shape = (50, 60, 50)
    brain_voxels = np.prod(brain_shape)
    scaling_factor = brain_voxels / small_n_voxels
    estimated_full_tfce = tfce_time * scaling_factor

    print(f"Estimated TFCE (full brain): {estimated_full_tfce:.4f}s")
    print(
        f"Estimated 2500 permutations: {estimated_full_tfce * 2500:.1f}s ({estimated_full_tfce * 2500 / 60:.1f} min)"
    )

    # 4. FSL Comparison
    print("\n4. FSL BASELINE COMPARISON:")
    fsl_per_perm = 0.06  # FSL does 2500 in 150s
    our_per_perm = estimated_full_tfce + (
        gpu_time if "gpu_time" in locals() else cpu_time
    )

    print(f"FSL per permutation: {fsl_per_perm:.4f}s")
    print(f"Our per permutation: {our_per_perm:.4f}s")
    print(f"Slowdown factor: {our_per_perm/fsl_per_perm:.1f}x")

    # 5. Memory transfer overhead (if GPU available)
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        print("\n5. MEMORY TRANSFER ANALYSIS:")
        device = "mps" if torch.backends.mps.is_available() else "cuda"

        transfer_start = time.perf_counter()
        Y_gpu = torch.from_numpy(Y).to(device)
        X_gpu = torch.from_numpy(X).to(device)
        to_gpu_time = time.perf_counter() - transfer_start

        compute_start = time.perf_counter()
        # Simple GPU computation
        XtX = torch.mm(X_gpu.T, X_gpu)
        compute_time = time.perf_counter() - compute_start

        transfer_back_start = time.perf_counter()
        result_cpu = XtX.cpu().numpy()
        to_cpu_time = time.perf_counter() - transfer_back_start

        total_transfer = to_gpu_time + to_cpu_time

        print(f"CPU → GPU: {to_gpu_time:.4f}s")
        print(f"GPU compute: {compute_time:.4f}s")
        print(f"GPU → CPU: {to_cpu_time:.4f}s")
        print(f"Transfer overhead: {total_transfer/compute_time:.1f}x compute time")

    print("\n" + "=" * 50)
    print("BOTTLENECK ANALYSIS:")
    print(
        f"1. GLM Computation: {'✅ GPU accelerated' if 'gpu_time' in locals() else '⚠️ CPU only'}"
    )
    print(
        f"2. TFCE Processing: ⚠️ MAJOR BOTTLENECK (~{estimated_full_tfce:.1f}s per permutation)"
    )
    print(
        f"3. Memory Transfers: {'⚠️ Significant overhead' if 'total_transfer' in locals() and total_transfer/compute_time > 1 else '✅ Acceptable'}"
    )

    print("\nRECOMMENDATIONS:")
    print("1. CRITICAL: Optimize TFCE algorithm - consider parallel processing")
    print("2. Minimize CPU-GPU transfers in permutation loops")
    print("3. Investigate FSL's TFCE implementation for algorithmic differences")


if __name__ == "__main__":
    main()
