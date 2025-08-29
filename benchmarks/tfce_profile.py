"""Focused TFCE performance profiling."""

import time

import numpy as np

from accelperm.core.tfce import TFCEProcessor


def main():
    print("=== TFCE PERFORMANCE PROFILING ===")
    print("(Suspected major bottleneck)\n")

    # Test different brain sizes
    test_cases = [
        {"name": "Tiny", "shape": (20, 24, 20), "description": "Quick test"},
        {"name": "Small", "shape": (30, 36, 30), "description": "Reduced resolution"},
        {"name": "Medium", "shape": (40, 48, 40), "description": "Standard resolution"},
        {
            "name": "Large",
            "shape": (50, 60, 50),
            "description": "High resolution (typical)",
        },
    ]

    tfce_processor = TFCEProcessor()

    results = {}

    for case in test_cases:
        shape = case["shape"]
        n_voxels = np.prod(shape)

        print(
            f"\n{case['name']} Brain ({case['description']}): {shape} = {n_voxels:,} voxels"
        )
        print("-" * 60)

        # Create realistic statistical map
        np.random.seed(42)
        t_stats = np.random.randn(n_voxels).astype(np.float32)

        # Add some significant clusters (2% of voxels)
        n_signal = max(1, int(0.02 * n_voxels))
        signal_indices = np.random.choice(n_voxels, size=n_signal, replace=False)
        t_stats[signal_indices] += np.random.uniform(
            3.0, 6.0, n_signal
        )  # Strong signal

        # Time TFCE enhancement
        start_time = time.perf_counter()
        enhanced = tfce_processor.enhance(t_stats, shape)
        elapsed = time.perf_counter() - start_time

        results[case["name"]] = {
            "time": elapsed,
            "voxels": n_voxels,
            "time_per_voxel": elapsed / n_voxels * 1e6,  # microseconds per voxel
        }

        print(f"TFCE Time: {elapsed:.4f}s")
        print(f"Time per voxel: {elapsed/n_voxels*1e6:.2f} μs/voxel")
        print(f"Enhanced max: {np.max(enhanced):.2f}")

        # Extrapolate to permutation testing
        estimated_100_perms = elapsed * 100
        estimated_2500_perms = elapsed * 2500

        print(
            f"Est. 100 permutations: {estimated_100_perms:.1f}s ({estimated_100_perms/60:.1f} min)"
        )
        print(
            f"Est. 2500 permutations: {estimated_2500_perms:.1f}s ({estimated_2500_perms/60:.1f} min)"
        )

        # Stop if already too slow
        if estimated_2500_perms > 300:  # 5 minutes
            print(
                f"⚠️  Would take >{estimated_2500_perms/60:.1f} minutes for 2500 permutations!"
            )
        if estimated_2500_perms > 600:  # 10 minutes
            print("🛑 Stopping here - already too slow for larger tests")
            break

    # Analysis
    print("\n" + "=" * 60)
    print("PERFORMANCE ANALYSIS:")
    print("=" * 60)

    for name, result in results.items():
        print(
            f"{name:>8}: {result['time']:.4f}s ({result['time_per_voxel']:.1f} μs/voxel)"
        )

    # Compare to FSL baseline
    print("\n📊 FSL BASELINE COMPARISON:")
    fsl_total_time = 150  # seconds for 2500 permutations
    fsl_per_perm = fsl_total_time / 2500  # ~0.06s per permutation

    print(f"FSL per permutation: {fsl_per_perm:.4f}s")

    for name, result in results.items():
        our_per_perm = result["time"]  # Just TFCE, not including GLM
        slowdown = our_per_perm / fsl_per_perm
        print(f"Our TFCE ({name}): {our_per_perm:.4f}s ({slowdown:.1f}x vs FSL TOTAL)")

    # Find the breaking point
    print("\n🎯 ROOT CAUSE ANALYSIS:")
    if results:
        best_case = min(results.items(), key=lambda x: x[1]["time"])
        worst_case = max(results.items(), key=lambda x: x[1]["time"])

        print(
            f"Best case ({best_case[0]}): {best_case[1]['time']:.4f}s per permutation"
        )
        print(
            f"This would take {best_case[1]['time'] * 2500:.1f}s ({best_case[1]['time'] * 2500 / 60:.1f} min) for 2500"
        )

        if best_case[1]["time"] > fsl_per_perm:
            tfce_overhead = best_case[1]["time"] / fsl_per_perm
            print(
                f"🔍 TFCE alone is {tfce_overhead:.1f}x slower than FSL's ENTIRE pipeline!"
            )
            print("🚨 CRITICAL: TFCE implementation needs major optimization")

    print("\n💡 OPTIMIZATION PRIORITIES:")
    print("1. 🔥 TFCE algorithm optimization (connected components analysis)")
    print("2. 🏃 Consider parallel TFCE processing")
    print("3. 🔍 Study FSL's TFCE implementation for algorithmic differences")
    print("4. ⚡ GPU-accelerated connected components (if available)")


if __name__ == "__main__":
    main()
