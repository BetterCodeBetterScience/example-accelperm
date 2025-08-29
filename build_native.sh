#!/bin/bash

# Build script for GPU Connected Components native module
#
# This script compiles the C++ module with appropriate flags for the current platform
# and available GPU backends (CUDA, Metal).

set -e  # Exit on any error

echo "=== Building GPU Connected Components Native Module ==="

# Configuration
BUILD_DIR="build_native"
INSTALL_DIR="src/accelperm/native"
CMAKE_BUILD_TYPE="Release"
ENABLE_TESTS="ON"
ENABLE_CUDA="AUTO"  # AUTO, ON, OFF
ENABLE_METAL="AUTO" # AUTO, ON, OFF

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --debug)
            CMAKE_BUILD_TYPE="Debug"
            shift
            ;;
        --no-tests)
            ENABLE_TESTS="OFF"
            shift
            ;;
        --cuda)
            ENABLE_CUDA="ON"
            shift
            ;;
        --no-cuda)
            ENABLE_CUDA="OFF"
            shift
            ;;
        --metal)
            ENABLE_METAL="ON"
            shift
            ;;
        --no-metal)
            ENABLE_METAL="OFF"
            shift
            ;;
        --clean)
            echo "Cleaning build directory..."
            rm -rf "$BUILD_DIR"
            shift
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --debug        Build in debug mode"
            echo "  --no-tests     Skip building tests"
            echo "  --cuda         Force enable CUDA"
            echo "  --no-cuda      Force disable CUDA"
            echo "  --metal        Force enable Metal"
            echo "  --no-metal     Force disable Metal"
            echo "  --clean        Clean build directory first"
            echo "  --help         Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Detect platform
PLATFORM="unknown"
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    PLATFORM="linux"
elif [[ "$OSTYPE" == "darwin"* ]]; then
    PLATFORM="macos"
elif [[ "$OSTYPE" == "msys" ]]; then
    PLATFORM="windows"
fi

echo "Platform: $PLATFORM"
echo "Build type: $CMAKE_BUILD_TYPE"

# Check for required tools
if ! command -v cmake &> /dev/null; then
    echo "Error: CMake not found. Please install CMake first."
    exit 1
fi

if ! command -v make &> /dev/null && ! command -v ninja &> /dev/null; then
    echo "Error: Neither make nor ninja found. Please install build tools."
    exit 1
fi

# Auto-detect GPU backends
if [[ "$ENABLE_CUDA" == "AUTO" ]]; then
    if command -v nvcc &> /dev/null; then
        ENABLE_CUDA="ON"
        echo "CUDA detected: Enabling CUDA support"
    else
        ENABLE_CUDA="OFF"
        echo "CUDA not detected: Disabling CUDA support"
    fi
fi

if [[ "$ENABLE_METAL" == "AUTO" ]]; then
    if [[ "$PLATFORM" == "macos" ]]; then
        ENABLE_METAL="ON"
        echo "macOS detected: Enabling Metal support"
    else
        ENABLE_METAL="OFF"
        echo "Non-macOS platform: Disabling Metal support"
    fi
fi

# Create build directory
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# Configure CMake
CMAKE_ARGS=(
    "-DCMAKE_BUILD_TYPE=$CMAKE_BUILD_TYPE"
    "-DBUILD_TESTS=$ENABLE_TESTS"
)

# Add CUDA configuration if available
if [[ "$ENABLE_CUDA" == "ON" ]]; then
    CMAKE_ARGS+=("-DCMAKE_CUDA_COMPILER=nvcc")
fi

# Use Ninja if available (faster builds)
if command -v ninja &> /dev/null; then
    CMAKE_ARGS+=("-GNinja")
    BUILD_COMMAND="ninja"
else
    BUILD_COMMAND="make -j$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
fi

echo "Configuring with CMake..."
echo "Arguments: ${CMAKE_ARGS[@]}"
cmake "${CMAKE_ARGS[@]}" ../src/accelperm/native

# Build
echo "Building..."
$BUILD_COMMAND

# Run tests if enabled
if [[ "$ENABLE_TESTS" == "ON" ]]; then
    echo "Running tests..."
    if [[ -f "test_gpu_cc" ]]; then
        ./test_gpu_cc
    else
        echo "Warning: Test executable not found"
    fi
fi

# Install library
echo "Installing library..."
LIBRARY_NAME=""
if [[ "$PLATFORM" == "linux" ]]; then
    LIBRARY_NAME="libgpu_connected_components.so"
elif [[ "$PLATFORM" == "macos" ]]; then
    LIBRARY_NAME="libgpu_connected_components.dylib"
elif [[ "$PLATFORM" == "windows" ]]; then
    LIBRARY_NAME="gpu_connected_components.dll"
fi

if [[ -f "$LIBRARY_NAME" ]]; then
    cp "$LIBRARY_NAME" "../$INSTALL_DIR/"
    echo "Library installed to $INSTALL_DIR/$LIBRARY_NAME"
else
    echo "Warning: Library file not found: $LIBRARY_NAME"
    ls -la
fi

# Go back to original directory
cd ..

echo ""
echo "=== Build Summary ==="
echo "Platform: $PLATFORM"
echo "Build type: $CMAKE_BUILD_TYPE"
echo "CUDA support: $ENABLE_CUDA"
echo "Metal support: $ENABLE_METAL"
echo "Tests: $ENABLE_TESTS"
echo "Library: $INSTALL_DIR/$LIBRARY_NAME"

# Show next steps
echo ""
echo "=== Next Steps ==="
echo "1. Test the Python interface:"
echo "   python -c \"from accelperm.core.gpu_connected_components import GPUConnectedComponents; print('Success!')\""
echo ""
echo "2. Run integration tests:"
echo "   uv run pytest tests/unit/test_gpu_connected_components.py -v"
echo ""
echo "3. Benchmark performance:"
echo "   uv run python benchmarks/gpu_cc_benchmark.py"

echo ""
echo "Build completed successfully! 🚀"
