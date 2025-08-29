"""Hybrid CPU-GPU TFCE processing for optimal performance.

This approach combines the best of both worlds:
- GPU-accelerated GLM and statistical computations
- Parallel CPU-based TFCE processing (exact algorithm)
- Minimal CPU-GPU data transfers
- Maintains statistical accuracy while achieving significant speedup
"""

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import cpu_count
from typing import Optional, Union

import numpy as np
import torch

from accelperm.core.tfce import TFCEProcessor


def _tfce_worker(args: tuple) -> tuple[int, np.ndarray]:
    """
    Worker function for parallel TFCE processing.

    Args:
        args: Tuple containing (permutation_index, stat_map, spatial_shape, tfce_params)

    Returns:
        Tuple of (permutation_index, tfce_enhanced_map)
    """
    perm_idx, stat_map, spatial_shape, tfce_params = args

    # Create TFCE processor in worker with specified parameters
    tfce_processor = TFCEProcessor(
        height_power=tfce_params.get("H", 2.0),
        extent_power=tfce_params.get("E", 0.5),
        connectivity=tfce_params.get("connectivity", 6),
        n_steps=tfce_params.get("n_steps", 100),
    )

    # Process TFCE
    enhanced = tfce_processor.enhance(stat_map, spatial_shape)

    return perm_idx, enhanced


class HybridTFCEProcessor:
    """
    Hybrid CPU-GPU TFCE processor for optimal performance.

    Strategy:
    1. Keep GLM computations on GPU for maximum throughput
    2. Transfer only t-statistics to CPU for TFCE processing
    3. Use parallel CPU processing for exact TFCE algorithm
    4. Return only final TFCE maximum values to GPU if needed
    """

    def __init__(self, max_workers: Optional[int] = None):
        """
        Initialize hybrid TFCE processor.

        Args:
            max_workers: Maximum parallel workers (default: min(8, cpu_count()))
        """
        # Optimize for TFCE workload - use moderate parallelism
        if max_workers is None:
            max_workers = min(8, cpu_count())  # Don't oversubscribe

        self.max_workers = max_workers
        self.cpu_processor = TFCEProcessor()  # For single TFCE calls

        print(f"HybridTFCEProcessor: Using {self.max_workers} parallel workers")

    def process_permutation_batch(
        self,
        t_stats_batch: Union[torch.Tensor, np.ndarray],
        spatial_shape: tuple[int, int, int],
        height_power: float = 2.0,
        extent_power: float = 0.5,
        connectivity: int = 6,
        n_steps: int = 100,
        return_max_only: bool = True,
    ) -> Union[np.ndarray, list[np.ndarray]]:
        """
        Process a batch of t-statistic maps with parallel TFCE.

        Args:
            t_stats_batch: T-statistics (n_voxels, n_permutations) or (n_permutations, n_voxels)
            spatial_shape: 3D spatial dimensions (d, h, w)
            height_power: TFCE height exponent (H parameter)
            extent_power: TFCE extent exponent (E parameter)
            connectivity: Connectivity (6, 18, or 26)
            n_steps: Number of threshold steps
            return_max_only: If True, return only max TFCE values per permutation

        Returns:
            If return_max_only: np.ndarray of shape (n_permutations,)
            Otherwise: List of enhanced maps
        """
        # Convert to numpy if needed
        if isinstance(t_stats_batch, torch.Tensor):
            t_stats_batch = t_stats_batch.cpu().numpy()

        # Handle different input shapes
        if t_stats_batch.ndim == 2:
            if t_stats_batch.shape[1] == np.prod(spatial_shape):
                # Shape: (n_permutations, n_voxels)
                n_permutations, n_voxels = t_stats_batch.shape
            elif t_stats_batch.shape[0] == np.prod(spatial_shape):
                # Shape: (n_voxels, n_permutations) - transpose
                t_stats_batch = t_stats_batch.T
                n_permutations, n_voxels = t_stats_batch.shape
            else:
                raise ValueError(
                    f"Cannot determine permutation dimension from shape {t_stats_batch.shape}"
                )
        else:
            raise ValueError(f"Expected 2D input, got {t_stats_batch.ndim}D")

        # Validate spatial shape
        if n_voxels != np.prod(spatial_shape):
            raise ValueError(
                f"n_voxels {n_voxels} doesn't match spatial_shape {spatial_shape}"
            )

        # Prepare TFCE parameters
        tfce_params = {
            "height_power": height_power,
            "extent_power": extent_power,
            "H": height_power,  # Backward compatibility alias
            "E": extent_power,  # Backward compatibility alias
            "connectivity": connectivity,
            "n_steps": n_steps,
        }

        # Create work items for parallel processing
        work_items = [
            (perm_idx, t_stats_batch[perm_idx], spatial_shape, tfce_params)
            for perm_idx in range(n_permutations)
        ]

        # Process in parallel
        start_time = time.perf_counter()

        if return_max_only:
            max_tfce_values = np.zeros(n_permutations, dtype=np.float32)
        else:
            enhanced_maps = [None] * n_permutations

        # Use ProcessPoolExecutor for true parallelism
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all jobs
            future_to_idx = {
                executor.submit(_tfce_worker, work_item): work_item[0]
                for work_item in work_items
            }

            # Collect results as they complete
            completed = 0
            for future in as_completed(future_to_idx):
                perm_idx, enhanced_map = future.result()

                if return_max_only:
                    max_tfce_values[perm_idx] = np.max(enhanced_map)
                else:
                    enhanced_maps[perm_idx] = enhanced_map

                completed += 1

                # Progress reporting
                if completed % max(1, n_permutations // 10) == 0:
                    elapsed = time.perf_counter() - start_time
                    progress = completed / n_permutations
                    eta = elapsed / progress * (1 - progress) if progress > 0 else 0
                    print(
                        f"  TFCE Progress: {completed}/{n_permutations} ({progress*100:.1f}%) "
                        f"ETA: {eta:.1f}s"
                    )

        elapsed_total = time.perf_counter() - start_time
        avg_per_perm = elapsed_total / n_permutations

        print(
            f"  TFCE Completed: {n_permutations} permutations in {elapsed_total:.2f}s "
            f"({avg_per_perm:.4f}s per permutation)"
        )

        return max_tfce_values if return_max_only else enhanced_maps

    def enhance(
        self,
        stat_map: Union[torch.Tensor, np.ndarray],
        spatial_shape: tuple[int, ...],
        **kwargs,
    ) -> np.ndarray:
        """
        Single TFCE enhancement (compatible with existing interface).
        """
        return self.cpu_processor.enhance(stat_map, spatial_shape, **kwargs)

    def estimate_performance(
        self, spatial_shape: tuple[int, int, int], n_permutations: int = 2500
    ) -> dict:
        """
        Estimate performance for given problem size.

        Args:
            spatial_shape: 3D dimensions
            n_permutations: Number of permutations

        Returns:
            Dictionary with performance estimates
        """
        n_voxels = np.prod(spatial_shape)

        # Run a small benchmark
        print(
            f"Estimating performance for {spatial_shape} × {n_permutations} permutations..."
        )

        # Create small test
        n_test = min(10, n_permutations)
        np.random.seed(42)
        test_stats = np.random.randn(n_test, n_voxels).astype(np.float32)

        # Add some signal
        for i in range(n_test):
            signal_voxels = np.random.choice(
                n_voxels, size=int(0.01 * n_voxels), replace=False
            )
            test_stats[i, signal_voxels] += 4.0

        # Benchmark
        start = time.perf_counter()
        max_values = self.process_permutation_batch(
            test_stats, spatial_shape, return_max_only=True
        )
        elapsed = time.perf_counter() - start

        # Extrapolate
        time_per_perm = elapsed / n_test
        estimated_total = time_per_perm * n_permutations

        # Compare to FSL baseline
        fsl_baseline = 150  # seconds for 2500 permutations
        fsl_per_perm = fsl_baseline / 2500

        return {
            "time_per_permutation": time_per_perm,
            "estimated_total_time": estimated_total,
            "estimated_total_minutes": estimated_total / 60,
            "fsl_baseline_total": fsl_baseline,
            "fsl_per_permutation": fsl_per_perm,
            "speedup_vs_fsl": fsl_per_perm / time_per_perm
            if time_per_perm > 0
            else float("inf"),
            "parallel_workers": self.max_workers,
            "test_permutations": n_test,
            "max_tfce_values": max_values,
        }


def benchmark_hybrid_tfce():
    """Benchmark hybrid CPU-GPU TFCE approach."""
    print("=== HYBRID TFCE BENCHMARK ===")
    print("Strategy: GPU GLM + Parallel CPU TFCE\n")

    # Test different problem sizes
    test_cases = [
        {"shape": (20, 24, 20), "perms": 100, "name": "Small"},
        {"shape": (30, 36, 30), "perms": 250, "name": "Medium"},
        {"shape": (40, 48, 40), "perms": 500, "name": "Large"},
    ]

    hybrid_processor = HybridTFCEProcessor()

    for case in test_cases:
        shape = case["shape"]
        n_perms = case["perms"]

        print(f"\n{case['name']} Test: {shape} × {n_perms} permutations")
        print("=" * 60)

        performance = hybrid_processor.estimate_performance(shape, n_perms)

        print("Results:")
        print(f"  Time per permutation: {performance['time_per_permutation']:.4f}s")
        print(
            f"  Estimated total time: {performance['estimated_total_minutes']:.1f} minutes"
        )
        print(f"  Parallel workers: {performance['parallel_workers']}")
        print(
            f"  FSL comparison: {performance['speedup_vs_fsl']:.2f}x {'faster' if performance['speedup_vs_fsl'] > 1 else 'slower'}"
        )

        # Extrapolate to 2500 permutations
        full_time = performance["time_per_permutation"] * 2500
        print(
            f"  Extrapolated 2500 perms: {full_time:.1f}s ({full_time/60:.1f} minutes)"
        )

        if full_time < 300:  # 5 minutes
            print("  ✅ VIABLE: Fast enough for practical use!")
        elif full_time < 600:  # 10 minutes
            print("  ⚠️  ACCEPTABLE: Usable but slower than target")
        else:
            print("  ❌ TOO SLOW: Still needs optimization")


if __name__ == "__main__":
    benchmark_hybrid_tfce()
