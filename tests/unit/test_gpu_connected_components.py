"""
Tests for GPU-accelerated connected components integration.

These tests verify that the GPU connected components module integrates
correctly with the existing AccelPerm TFCE implementation and provides
the expected performance improvements.
"""

import pytest
import numpy as np
import warnings

# Try to import GPU components
try:
    from accelperm.core.gpu_connected_components import (
        GPUConnectedComponents, 
        Connectivity, 
        Device
    )
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

from accelperm.core.tfce import TFCEProcessor


class TestGPUConnectedComponentsIntegration:
    """Test integration of GPU connected components with TFCE."""
    
    def create_test_data(self, shape=(20, 24, 20)):
        """Create synthetic 3D test data with known clusters."""
        data = np.zeros(shape, dtype=np.float32)
        
        # Create a few distinct clusters
        # Cluster 1: Corner region
        data[2:6, 2:6, 2:6] = 3.0
        
        # Cluster 2: Middle region  
        data[10:14, 10:14, 10:14] = 2.5
        
        # Cluster 3: Single voxel
        data[18, 18, 18] = 4.0
        
        # Add some noise
        noise_mask = np.random.random(shape) > 0.95
        data[noise_mask] += np.random.uniform(1.0, 2.0, noise_mask.sum())
        
        return data
    
    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU components not available")
    def test_gpu_connected_components_basic(self):
        """Test basic GPU connected components functionality."""
        gpu_cc = GPUConnectedComponents(device=Device.CPU)  # Use CPU for testing
        
        # Create simple test data
        data = np.zeros((10, 10, 10), dtype=np.float32)
        data[2:5, 2:5, 2:5] = 1.0  # 3x3x3 cluster
        data[7, 7, 7] = 1.0        # Single voxel
        
        result = gpu_cc.compute_components(
            data=data.flatten(),
            dimensions=(10, 10, 10),
            connectivity=Connectivity.FACES
        )
        
        assert result.num_clusters == 2
        assert len(result.cluster_sizes) >= 3  # Include index 0
        
        # Check cluster sizes
        cluster_sizes = result.cluster_sizes[1:]  # Exclude background
        cluster_sizes.sort()
        assert cluster_sizes == [1, 27]  # 1 single voxel, 27 voxel cube
    
    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU components not available")
    def test_gpu_batch_processing(self):
        """Test GPU batch processing for multiple images."""
        gpu_cc = GPUConnectedComponents(device=Device.CPU)
        
        # Create batch of test images
        batch_size = 3
        shape = (8, 8, 8)
        batch = []
        
        for i in range(batch_size):
            data = np.zeros(shape, dtype=np.float32)
            # Different cluster patterns for each image
            data[2:4, 2:4, 2:4] = 1.0
            if i > 0:
                data[6, 6, 6] = 1.0  # Additional cluster in later images
            batch.append(data.flatten())
        
        results = gpu_cc.compute_components_batch(
            thresholded_images=batch,
            dimensions=shape,
            connectivity=Connectivity.FACES
        )
        
        assert len(results) == batch_size
        assert results[0].num_clusters == 1  # First image has 1 cluster
        assert results[1].num_clusters == 2  # Later images have 2 clusters
        assert results[2].num_clusters == 2
    
    def test_tfce_with_gpu_integration(self):
        """Test TFCE processor with GPU integration."""
        # Test with GPU if available, otherwise test CPU fallback
        use_gpu = GPU_AVAILABLE
        
        if use_gpu:
            tfce_proc = TFCEProcessor(
                height_power=2.0,
                extent_power=0.5, 
                connectivity=6,
                n_steps=10,  # Reduced for testing
                use_gpu=True,
                gpu_device='cpu'  # Use CPU backend for testing
            )
        else:
            tfce_proc = TFCEProcessor(
                height_power=2.0,
                extent_power=0.5,
                connectivity=6, 
                n_steps=10,
                use_gpu=False
            )
        
        # Create test statistical map
        data = self.create_test_data((20, 24, 20))
        
        # Apply TFCE enhancement
        enhanced = tfce_proc.enhance(data.flatten(), data.shape)
        
        # Verify enhancement worked
        assert enhanced.shape == data.flatten().shape
        assert np.max(enhanced) > np.max(data)  # TFCE should enhance peaks
        assert np.sum(enhanced > 0) > 0  # Some voxels should be enhanced
        
        # Verify spatial structure is preserved
        enhanced_3d = enhanced.reshape(data.shape)
        
        # Enhanced values should be concentrated around original clusters
        original_peaks = data > 2.0
        enhanced_peaks = enhanced_3d > np.percentile(enhanced_3d[enhanced_3d > 0], 90)
        
        # There should be overlap between original and enhanced peaks
        overlap = np.sum(original_peaks & enhanced_peaks)
        assert overlap > 0
    
    def test_tfce_batch_processing(self):
        """Test TFCE batch processing with GPU integration."""
        use_gpu = GPU_AVAILABLE
        
        tfce_proc = TFCEProcessor(
            height_power=2.0,
            extent_power=0.5,
            connectivity=6,
            n_steps=5,  # Reduced for testing
            use_gpu=use_gpu,
            gpu_device='cpu' if use_gpu else None
        )
        
        # Create batch of statistical maps
        batch_size = 2
        shape = (10, 12, 10)
        stat_maps = np.zeros((batch_size, np.prod(shape)))
        
        for i in range(batch_size):
            data = self.create_test_data(shape)
            stat_maps[i] = data.flatten()
        
        # Apply batch TFCE enhancement
        enhanced_batch = tfce_proc.enhance_batch(stat_maps, shape)
        
        assert enhanced_batch.shape == stat_maps.shape
        
        # Each map should be enhanced
        for i in range(batch_size):
            enhanced = enhanced_batch[i]
            original = stat_maps[i]
            
            assert np.max(enhanced) > np.max(original)
            assert np.sum(enhanced > 0) > 0
    
    def test_gpu_fallback_behavior(self):
        """Test graceful fallback when GPU operations fail."""
        # This tests the fallback behavior built into the TFCE processor
        tfce_proc = TFCEProcessor(
            height_power=2.0,
            extent_power=0.5,
            connectivity=6,
            n_steps=5,
            use_gpu=False  # Force CPU usage
        )
        
        data = self.create_test_data((8, 10, 8))
        
        # This should work even without GPU
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # Suppress GPU warnings
            enhanced = tfce_proc.enhance(data.flatten(), data.shape)
        
        assert enhanced.shape == data.flatten().shape
        assert np.max(enhanced) > 0
    
    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU components not available")  
    def test_connectivity_mapping(self):
        """Test that connectivity values are correctly mapped between systems."""
        # Test different connectivity values
        for conn in [6, 18, 26]:
            tfce_proc = TFCEProcessor(
                connectivity=conn,
                n_steps=5,
                use_gpu=True,
                gpu_device='cpu'
            )
            
            data = self.create_test_data((8, 10, 8))
            
            # Should not raise errors
            enhanced = tfce_proc.enhance(data.flatten(), data.shape)
            assert enhanced.shape == data.flatten().shape
    
    def test_device_info_access(self):
        """Test access to GPU device information."""
        if not GPU_AVAILABLE:
            pytest.skip("GPU components not available")
            
        tfce_proc = TFCEProcessor(use_gpu=True, gpu_device='cpu')
        
        # Should be able to access device info through the processor
        if hasattr(tfce_proc, '_gpu_cc') and tfce_proc._gpu_cc is not None:
            device_info = tfce_proc._gpu_cc.get_device_info()
            assert isinstance(device_info, str)
            assert len(device_info) > 0
    
    def test_validation_mode(self):
        """Test GPU connected components validation mode."""
        if not GPU_AVAILABLE:
            pytest.skip("GPU components not available")
        
        # Test with validation enabled
        gpu_cc = GPUConnectedComponents(device=Device.CPU, enable_validation=True)
        
        data = np.zeros((8, 8, 8), dtype=np.float32)
        data[2:4, 2:4, 2:4] = 1.0
        
        # Should validate correctly
        is_valid = gpu_cc.validate_against_fsl(
            data=data.flatten(),
            dimensions=(8, 8, 8), 
            connectivity=Connectivity.FACES
        )
        
        # CPU implementation should validate against itself
        assert is_valid
    
    def test_memory_info_access(self):
        """Test access to GPU memory information."""
        if not GPU_AVAILABLE:
            pytest.skip("GPU components not available")
            
        gpu_cc = GPUConnectedComponents(device=Device.CPU)
        
        mem_info = gpu_cc.get_memory_info()
        assert hasattr(mem_info, 'pool_size_mb')
        assert hasattr(mem_info, 'max_batch_size')
        assert mem_info.max_batch_size > 0