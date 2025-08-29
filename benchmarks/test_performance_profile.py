"""Performance profiling tests for AccelPerm core components.

This module provides comprehensive profiling of the key components
to identify performance bottlenecks compared to FSL randomise.
"""

import time
from typing import Any, Optional

import numpy as np
import psutil
import pytest
import torch

from accelperm.backends.cpu import CPUBackend
from accelperm.backends.gpu_optimized import GPUOptimizedBackend
from accelperm.core.corrections import ClusterCorrection, FDRCorrection, FWERCorrection
from accelperm.core.tfce import TFCEProcessor


class PerformanceProfiler:
    """Utility class for detailed performance profiling."""

    def __init__(self):
        self.timings: dict[str, float] = {}
        self.memory_usage: dict[str, float] = {}
        self.gpu_memory: dict[str, Optional[float]] = {}

    def start_timing(self, operation_name: str) -> None:
        """Start timing an operation."""
        self.timings[f"{operation_name}_start"] = time.perf_counter()

        # Track memory usage
        process = psutil.Process()
        self.memory_usage[f"{operation_name}_start"] = (
            process.memory_info().rss / 1024**3
        )  # GB

        # Track GPU memory if available
        if torch.backends.mps.is_available():
            # MPS doesn't have memory stats like CUDA, so we'll track differently
            self.gpu_memory[f"{operation_name}_start"] = None
        elif torch.cuda.is_available():
            self.gpu_memory[f"{operation_name}_start"] = (
                torch.cuda.memory_allocated() / 1024**3
            )  # GB

    def end_timing(self, operation_name: str) -> float:
        """End timing an operation and return elapsed time."""
        end_time = time.perf_counter()
        start_time = self.timings[f"{operation_name}_start"]
        elapsed = end_time - start_time
        self.timings[operation_name] = elapsed

        # Track final memory usage
        process = psutil.Process()
        self.memory_usage[f"{operation_name}_end"] = (
            process.memory_info().rss / 1024**3
        )  # GB
        self.memory_usage[f"{operation_name}_peak"] = (
            self.memory_usage[f"{operation_name}_end"]
            - self.memory_usage[f"{operation_name}_start"]
        )

        # Track final GPU memory
        if torch.cuda.is_available():
            self.gpu_memory[f"{operation_name}_end"] = (
                torch.cuda.memory_allocated() / 1024**3
            )  # GB

        return elapsed

    def get_summary(self) -> dict[str, Any]:
        """Get comprehensive performance summary."""
        return {
            "timings": {
                k: v for k, v in self.timings.items() if not k.endswith("_start")
            },
            "memory_usage": {
                k: v for k, v in self.memory_usage.items() if k.endswith("_peak")
            },
            "gpu_memory": {
                k: v
                for k, v in self.gpu_memory.items()
                if k.endswith("_end") and v is not None
            },
        }


def create_test_data(
    n_voxels: int = 125000, n_subjects: int = 20, n_permutations: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create realistic test data for profiling.

    Args:
        n_voxels: Number of voxels (default matches typical brain mask)
        n_subjects: Number of subjects
        n_permutations: Number of permutations

    Returns:
        Y: Voxel data (n_voxels, n_subjects)
        X: Design matrix (n_subjects, n_regressors=2)
        contrasts: Contrast matrix (1, n_regressors)
    """
    np.random.seed(42)  # Reproducible

    # Create realistic fMRI data with spatial autocorrelation
    Y = np.random.randn(n_voxels, n_subjects).astype(np.float32)

    # Add some signal to specific voxels
    signal_voxels = np.random.choice(n_voxels, size=int(0.01 * n_voxels), replace=False)
    Y[signal_voxels, :] += np.random.randn(len(signal_voxels), 1) * 2

    # Simple two-sample design
    X = np.column_stack(
        [
            np.ones(n_subjects),  # Intercept
            np.concatenate(
                [np.ones(n_subjects // 2), np.zeros(n_subjects // 2)]
            ),  # Group contrast
        ]
    ).astype(np.float32)

    # One sample t-test contrast
    contrasts = np.array([[0, 1]], dtype=np.float32)

    return Y, X, contrasts


class TestPerformanceProfiling:
    """Comprehensive performance profiling test suite."""

    @pytest.fixture
    def profiler(self):
        """Create a performance profiler instance."""
        return PerformanceProfiler()

    @pytest.fixture
    def small_dataset(self):
        """Small dataset for quick profiling."""
        return create_test_data(n_voxels=10000, n_subjects=20, n_permutations=10)

    @pytest.fixture
    def medium_dataset(self):
        """Medium dataset similar to real analyses."""
        return create_test_data(n_voxels=125000, n_subjects=20, n_permutations=100)

    @pytest.fixture
    def large_dataset(self):
        """Large dataset for stress testing."""
        return create_test_data(n_voxels=250000, n_subjects=50, n_permutations=100)

    def test_glm_computation_profiling(self, profiler, medium_dataset, benchmark):
        """Profile GLM computation across different backends."""
        Y, X, contrasts = medium_dataset

        def profile_cpu_backend():
            profiler.start_timing("cpu_glm")
            cpu_backend = CPUBackend()
            result = cpu_backend.compute_glm(Y, X, contrasts)
            cpu_time = profiler.end_timing("cpu_glm")
            return result, cpu_time

        def profile_gpu_backend():
            if not torch.backends.mps.is_available():
                return None, 0.0

            profiler.start_timing("gpu_glm")
            gpu_backend = GPUOptimizedBackend()
            result = gpu_backend.compute_glm(Y, X, contrasts)
            gpu_time = profiler.end_timing("gpu_glm")
            return result, gpu_time

        # Benchmark CPU
        cpu_result, cpu_time = benchmark(profile_cpu_backend)

        # Benchmark GPU if available
        if torch.backends.mps.is_available():
            gpu_result, gpu_time = profile_gpu_backend()

            print("\nGLM Performance Comparison:")
            print(f"CPU Time: {cpu_time:.4f}s")
            print(f"GPU Time: {gpu_time:.4f}s")
            if gpu_time > 0:
                print(f"GPU Speedup: {cpu_time/gpu_time:.2f}x")

        return profiler.get_summary()

    def test_permutation_performance_scaling(self, profiler, medium_dataset, benchmark):
        """Profile permutation performance with different sample sizes."""
        Y, X, contrasts = medium_dataset

        permutation_counts = [10, 50, 100, 500, 1000]

        if torch.backends.mps.is_available():
            backend = GPUOptimizedBackend()
        else:
            backend = CPUBackend()

        def run_permutations(n_perms):
            profiler.start_timing(f"permute_{n_perms}")

            # Create permutation indices
            np.random.seed(42)
            n_subjects = X.shape[0]
            permutation_indices = [
                np.random.permutation(n_subjects) for _ in range(n_perms)
            ]

            # Run permutations
            null_stats = []
            for perm_idx in permutation_indices:
                X_perm = X[perm_idx]
                result = backend.compute_glm(Y, X_perm, contrasts)
                null_stats.append(result["t_stats"])

            elapsed = profiler.end_timing(f"permute_{n_perms}")
            return elapsed, len(null_stats)

        # Profile different permutation counts
        scaling_results = {}
        for n_perms in permutation_counts:
            elapsed, actual_perms = benchmark.pedantic(
                run_permutations, args=[n_perms], rounds=3, iterations=1
            )
            scaling_results[n_perms] = elapsed
            print(
                f"Permutations {n_perms}: {elapsed:.4f}s ({elapsed/n_perms*1000:.2f}ms per permutation)"
            )

        return scaling_results

    def test_tfce_performance_bottleneck(self, profiler, benchmark):
        """Profile TFCE processing - identified as major bottleneck."""
        # Create 3D statistical map for TFCE
        shape_3d = (50, 60, 50)  # Realistic brain dimensions
        spatial_shape = shape_3d
        n_voxels = np.prod(shape_3d)

        # Create realistic t-statistic map with clusters
        np.random.seed(42)
        t_map = np.random.randn(n_voxels).astype(np.float32)

        # Add some significant clusters
        cluster_voxels = np.random.choice(
            n_voxels, size=int(0.02 * n_voxels), replace=False
        )
        t_map[cluster_voxels] += 4.0  # Above threshold

        tfce_processor = TFCEProcessor()

        def single_tfce_enhancement():
            profiler.start_timing("tfce_single")
            enhanced = tfce_processor.enhance(t_map, spatial_shape)
            elapsed = profiler.end_timing("tfce_single")
            return enhanced, elapsed

        def batch_tfce_enhancement(n_permutations=100):
            """Test batch TFCE processing."""
            profiler.start_timing("tfce_batch")

            # Create batch of t-maps
            t_maps_batch = np.column_stack(
                [t_map + np.random.randn(n_voxels) * 0.5 for _ in range(n_permutations)]
            )

            # Process batch
            enhanced_batch = []
            for i in range(n_permutations):
                enhanced = tfce_processor.enhance(t_maps_batch[:, i], spatial_shape)
                enhanced_batch.append(enhanced)

            elapsed = profiler.end_timing("tfce_batch")
            return enhanced_batch, elapsed

        # Benchmark single TFCE
        enhanced_single, single_time = benchmark(single_tfce_enhancement)

        # Benchmark batch TFCE (simulating permutation testing)
        enhanced_batch, batch_time = batch_tfce_enhancement(100)

        print("\nTFCE Performance Analysis:")
        print(f"Single TFCE: {single_time:.4f}s")
        print(f"Batch TFCE (100 perms): {batch_time:.4f}s")
        print(f"Average per permutation: {batch_time/100:.4f}s")
        print(
            f"Estimated 2500 permutations: {batch_time/100*2500:.1f}s ({batch_time/100*2500/60:.1f} minutes)"
        )

        return {
            "single_tfce_time": single_time,
            "batch_tfce_time": batch_time,
            "per_permutation_time": batch_time / 100,
            "estimated_2500_perms": batch_time / 100 * 2500,
        }

    def test_memory_transfer_overhead(self, profiler, medium_dataset, benchmark):
        """Profile CPU-GPU data transfer overhead."""
        if not torch.backends.mps.is_available():
            pytest.skip("MPS not available for GPU transfer profiling")

        Y, X, contrasts = medium_dataset

        def cpu_to_gpu_transfer():
            profiler.start_timing("cpu_to_gpu")

            # Convert to PyTorch tensors on GPU
            Y_gpu = torch.from_numpy(Y).to("mps")
            X_gpu = torch.from_numpy(X).to("mps")
            contrasts_gpu = torch.from_numpy(contrasts).to("mps")

            elapsed = profiler.end_timing("cpu_to_gpu")
            return Y_gpu, X_gpu, contrasts_gpu, elapsed

        def gpu_to_cpu_transfer():
            profiler.start_timing("gpu_to_cpu")

            # Create GPU tensors
            Y_gpu = torch.from_numpy(Y).to("mps")

            # Transfer back
            Y_cpu = Y_gpu.cpu().numpy()

            elapsed = profiler.end_timing("gpu_to_cpu")
            return Y_cpu, elapsed

        def gpu_computation_only():
            profiler.start_timing("gpu_compute_only")

            Y_gpu = torch.from_numpy(Y).to("mps")
            X_gpu = torch.from_numpy(X).to("mps")

            # Compute GLM on GPU
            XtX = torch.mm(X_gpu.T, X_gpu)
            XtY = torch.mm(X_gpu.T, Y_gpu.T)

            # Simple computation
            result = torch.solve(XtY, XtX)[0]

            elapsed = profiler.end_timing("gpu_compute_only")
            return result, elapsed

        # Benchmark transfers
        tensors_gpu, to_gpu_time = benchmark(cpu_to_gpu_transfer)
        Y_back, to_cpu_time = benchmark(gpu_to_cpu_transfer)
        result, compute_time = benchmark(gpu_computation_only)

        print("\nMemory Transfer Analysis:")
        print(f"CPU → GPU transfer: {to_gpu_time:.4f}s")
        print(f"GPU → CPU transfer: {to_cpu_time:.4f}s")
        print(f"GPU computation: {compute_time:.4f}s")
        print(
            f"Transfer overhead: {(to_gpu_time + to_cpu_time)/compute_time:.1f}x computation time"
        )

        return {
            "cpu_to_gpu_time": to_gpu_time,
            "gpu_to_cpu_time": to_cpu_time,
            "gpu_compute_time": compute_time,
            "transfer_overhead_ratio": (to_gpu_time + to_cpu_time) / compute_time,
        }

    def test_chunking_overhead_analysis(self, profiler, benchmark):
        """Analyze overhead from chunking strategies."""
        # Test different chunk sizes with fixed dataset
        Y, X, contrasts = create_test_data(
            n_voxels=125000, n_subjects=20, n_permutations=500
        )

        chunk_sizes = [50, 100, 250, 500]  # Different permutation chunk sizes

        if torch.backends.mps.is_available():
            backend = GPUOptimizedBackend()
        else:
            backend = CPUBackend()

        def run_chunked_analysis(chunk_size):
            profiler.start_timing(f"chunk_{chunk_size}")

            n_permutations = 500
            n_chunks = (n_permutations + chunk_size - 1) // chunk_size

            # Simulate chunked processing
            null_distributions = []
            for chunk_idx in range(n_chunks):
                start_perm = chunk_idx * chunk_size
                end_perm = min(start_perm + chunk_size, n_permutations)
                actual_chunk_size = end_perm - start_perm

                # Process chunk
                chunk_results = []
                for i in range(actual_chunk_size):
                    perm_indices = np.random.permutation(X.shape[0])
                    X_perm = X[perm_indices]
                    result = backend.compute_glm(Y, X_perm, contrasts)
                    chunk_results.append(result["t_stats"])

                null_distributions.extend(chunk_results)

            elapsed = profiler.end_timing(f"chunk_{chunk_size}")
            return elapsed, len(null_distributions), n_chunks

        chunking_results = {}
        for chunk_size in chunk_sizes:
            elapsed, n_results, n_chunks = benchmark.pedantic(
                run_chunked_analysis, args=[chunk_size], rounds=2, iterations=1
            )
            chunking_results[chunk_size] = {
                "time": elapsed,
                "chunks": n_chunks,
                "time_per_chunk": elapsed / n_chunks,
            }
            print(
                f"Chunk size {chunk_size}: {elapsed:.2f}s, {n_chunks} chunks, {elapsed/n_chunks:.3f}s per chunk"
            )

        return chunking_results

    def test_correction_methods_performance(self, profiler, benchmark):
        """Profile different multiple comparison correction methods."""
        # Create test p-values
        n_voxels = 125000
        np.random.seed(42)
        p_values = np.random.uniform(0, 1, n_voxels).astype(np.float32)

        # Add some significant voxels
        sig_voxels = np.random.choice(
            n_voxels, size=int(0.01 * n_voxels), replace=False
        )
        p_values[sig_voxels] = np.random.uniform(0, 0.01, len(sig_voxels))

        # Test different correction methods
        corrections = {
            "fdr": FDRCorrection(),
            "fwer": FWERCorrection(),
        }

        # For cluster correction, we need 3D data
        shape_3d = (50, 60, 50)
        p_values_3d = p_values[: np.prod(shape_3d)].reshape(shape_3d)
        corrections["cluster"] = ClusterCorrection()

        correction_results = {}

        for name, correction_method in corrections.items():

            def run_correction():
                profiler.start_timing(f"correction_{name}")

                if name == "cluster":
                    # Cluster correction needs 3D data and null distributions
                    null_distributions = np.random.uniform(
                        0, 1, (100, np.prod(shape_3d))
                    )
                    result = correction_method.correct(
                        p_values_3d.flatten(),
                        alpha=0.05,
                        spatial_shape=shape_3d,
                        null_distributions=null_distributions,
                    )
                else:
                    result = correction_method.correct(p_values, alpha=0.05)

                elapsed = profiler.end_timing(f"correction_{name}")
                return result, elapsed

            corrected_result, elapsed = benchmark(run_correction)
            correction_results[name] = elapsed
            print(f"{name.upper()} correction: {elapsed:.4f}s")

        return correction_results

    def test_fsl_baseline_comparison(self, profiler, benchmark):
        """Compare performance against FSL randomise baseline expectations."""
        # FSL randomise baseline (from user reports):
        # - 2500 permutations with TFCE: ~150 seconds (2.5 minutes)
        # - That's ~0.06 seconds per permutation

        fsl_baseline = {
            "total_time_2500_perms": 150.0,  # seconds
            "time_per_permutation": 0.06,  # seconds
            "permutations": 2500,
        }

        # Our current estimate from TFCE profiling
        Y, X, contrasts = create_test_data(
            n_voxels=125000, n_subjects=20, n_permutations=1
        )

        if torch.backends.mps.is_available():
            backend = GPUOptimizedBackend()
        else:
            backend = CPUBackend()

        def single_full_permutation():
            """Time a single complete permutation including GLM + TFCE."""
            profiler.start_timing("full_permutation")

            # GLM computation
            perm_indices = np.random.permutation(X.shape[0])
            X_perm = X[perm_indices]
            glm_result = backend.compute_glm(Y, X_perm, contrasts)

            # TFCE enhancement (major bottleneck)
            shape_3d = (50, 50, 50)  # Match actual data size: 125000 voxels
            t_stats_3d = glm_result["t_stats"][: np.prod(shape_3d)]

            tfce_processor = TFCEProcessor()
            enhanced = tfce_processor.enhance(t_stats_3d, shape_3d)
            max_tfce = np.max(enhanced)

            elapsed = profiler.end_timing("full_permutation")
            return max_tfce, elapsed

        # Benchmark single permutation
        result, our_time_per_perm = benchmark(single_full_permutation)

        # Calculate projections
        our_projected_2500 = our_time_per_perm * 2500
        slowdown_factor = our_time_per_perm / fsl_baseline["time_per_permutation"]

        print("\n=== FSL BASELINE COMPARISON ===")
        print(f"FSL time per permutation: {fsl_baseline['time_per_permutation']:.4f}s")
        print(f"Our time per permutation: {our_time_per_perm:.4f}s")
        print(f"Slowdown factor: {slowdown_factor:.1f}x")
        print("")
        print(
            f"FSL 2500 permutations: {fsl_baseline['total_time_2500_perms']:.1f}s ({fsl_baseline['total_time_2500_perms']/60:.1f} min)"
        )
        print(
            f"Our projected 2500 perms: {our_projected_2500:.1f}s ({our_projected_2500/60:.1f} min)"
        )
        print("")
        if slowdown_factor > 2:
            print(f"⚠️  PERFORMANCE GAP: {slowdown_factor:.1f}x slower than FSL")
        else:
            print("✅ PERFORMANCE: Within 2x of FSL baseline")

        return {
            "fsl_time_per_perm": fsl_baseline["time_per_permutation"],
            "our_time_per_perm": our_time_per_perm,
            "slowdown_factor": slowdown_factor,
            "our_projected_2500": our_projected_2500,
            "fsl_baseline_2500": fsl_baseline["total_time_2500_perms"],
        }


if __name__ == "__main__":
    # Run specific profiling tests
    import sys

    profiler = PerformanceProfiler()

    if len(sys.argv) > 1 and sys.argv[1] == "tfce":
        # Quick TFCE profiling
        test = TestPerformanceProfiling()
        result = test.test_tfce_performance_bottleneck(profiler, lambda x: x())
        print(f"TFCE Analysis: {result}")
    elif len(sys.argv) > 1 and sys.argv[1] == "baseline":
        # Quick FSL comparison
        test = TestPerformanceProfiling()
        result = test.test_fsl_baseline_comparison(profiler, lambda x: x())
        print(f"FSL Comparison: {result}")
    else:
        print("Usage: python test_performance_profile.py [tfce|baseline]")
