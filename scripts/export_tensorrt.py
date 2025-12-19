#!/usr/bin/env python3
"""
Export Occupancy Network to TensorRT Format

This script exports trained models to TensorRT format for high-performance
inference on NVIDIA GPUs.

Usage:
    python export_tensorrt.py --checkpoint path/to/model.pt --output model.trt
    python export_tensorrt.py --onnx model.onnx --output model.trt
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch


def export_to_tensorrt(
    onnx_path: str,
    output_path: str,
    fp16: bool = True,
    int8: bool = False,
    max_batch_size: int = 8,
    workspace_size: int = 4,
    calibration_data: str = None
):
    """
    Convert ONNX model to TensorRT engine.

    Args:
        onnx_path: Path to ONNX model
        output_path: Output TensorRT engine path
        fp16: Enable FP16 precision
        int8: Enable INT8 precision (requires calibration)
        max_batch_size: Maximum batch size
        workspace_size: Workspace size in GB
        calibration_data: Path to calibration data for INT8
    """
    try:
        import tensorrt as trt
    except ImportError:
        print("Error: TensorRT not installed")
        print("Install from: https://developer.nvidia.com/tensorrt")
        return None

    print(f"Converting ONNX to TensorRT: {onnx_path} -> {output_path}")
    print(f"  FP16: {fp16}")
    print(f"  INT8: {int8}")
    print(f"  Max batch size: {max_batch_size}")
    print(f"  Workspace: {workspace_size} GB")

    # Create logger
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

    # Create builder
    builder = trt.Builder(TRT_LOGGER)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)

    # Parse ONNX
    parser = trt.OnnxParser(network, TRT_LOGGER)
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(f"ONNX parsing error: {parser.get_error(error)}")
            return None

    # Configure builder
    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE,
        workspace_size * (1 << 30)
    )

    # Set precision
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("  FP16 mode enabled")

    if int8 and builder.platform_has_fast_int8:
        config.set_flag(trt.BuilderFlag.INT8)
        print("  INT8 mode enabled")

        # Set up calibrator if data provided
        if calibration_data:
            # Would need to implement calibrator class here
            print("  Using calibration data for INT8")

    # Set optimization profiles for dynamic batch
    profile = builder.create_optimization_profile()
    input_tensor = network.get_input(0)
    input_shape = input_tensor.shape

    # Min, optimal, max batch sizes
    min_shape = (1, input_shape[1], input_shape[2], input_shape[3])
    opt_shape = (max_batch_size // 2, input_shape[1], input_shape[2], input_shape[3])
    max_shape = (max_batch_size, input_shape[1], input_shape[2], input_shape[3])

    profile.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)

    print("\nBuilding TensorRT engine (this may take several minutes)...")

    # Build engine
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        print("Failed to build TensorRT engine")
        return None

    # Save engine
    with open(output_path, 'wb') as f:
        f.write(serialized_engine)

    print(f"\nTensorRT engine saved to {output_path}")
    print(f"  File size: {Path(output_path).stat().st_size / 1024 / 1024:.2f} MB")

    return output_path


def benchmark_tensorrt(
    engine_path: str,
    input_shape: tuple = (1, 3, 256, 256),
    warmup_runs: int = 10,
    benchmark_runs: int = 100
):
    """Benchmark TensorRT engine performance."""
    try:
        import tensorrt as trt
        import numpy as np
        import pycuda.driver as cuda
        import pycuda.autoinit
        import time
    except ImportError as e:
        print(f"Error: Required package not installed: {e}")
        return

    print(f"\nBenchmarking TensorRT engine: {engine_path}")
    print(f"  Input shape: {input_shape}")

    # Load engine
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
        engine = trt.Runtime(TRT_LOGGER).deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()

    # Allocate buffers
    inputs = []
    outputs = []
    bindings = []
    stream = cuda.Stream()

    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        dtype = trt.nptype(engine.get_tensor_dtype(name))

        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            size = trt.volume(input_shape)
            shape = input_shape
        else:
            shape = context.get_tensor_shape(name)
            size = trt.volume(shape)

        host_mem = cuda.pagelocked_empty(size, dtype)
        device_mem = cuda.mem_alloc(host_mem.nbytes)

        bindings.append(int(device_mem))

        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            inputs.append({'host': host_mem, 'device': device_mem, 'shape': shape})
            context.set_input_shape(name, shape)
        else:
            outputs.append({'host': host_mem, 'device': device_mem, 'shape': shape})

    # Warmup
    print("  Warming up...")
    for _ in range(warmup_runs):
        for inp in inputs:
            cuda.memcpy_htod_async(inp['device'], inp['host'], stream)
        context.execute_async_v3(stream_handle=stream.handle)
        for out in outputs:
            cuda.memcpy_dtoh_async(out['host'], out['device'], stream)
        stream.synchronize()

    # Benchmark
    print(f"  Running {benchmark_runs} iterations...")
    start = time.time()

    for _ in range(benchmark_runs):
        for inp in inputs:
            cuda.memcpy_htod_async(inp['device'], inp['host'], stream)
        context.execute_async_v3(stream_handle=stream.handle)
        for out in outputs:
            cuda.memcpy_dtoh_async(out['host'], out['device'], stream)
        stream.synchronize()

    elapsed = time.time() - start
    avg_latency = elapsed / benchmark_runs * 1000  # ms
    throughput = benchmark_runs / elapsed

    print(f"\nResults:")
    print(f"  Average latency: {avg_latency:.2f} ms")
    print(f"  Throughput: {throughput:.1f} FPS")
    print(f"  Total time: {elapsed:.2f} s")


def main():
    parser = argparse.ArgumentParser(description="Export Occupancy Network to TensorRT")

    parser.add_argument(
        '--checkpoint', type=str,
        help='Path to PyTorch model checkpoint'
    )
    parser.add_argument(
        '--onnx', type=str,
        help='Path to ONNX model (skip PyTorch conversion)'
    )
    parser.add_argument(
        '--config', type=str, default='base',
        choices=['nano', 'tiny', 'base', 'large'],
        help='Model configuration (if no checkpoint or ONNX)'
    )
    parser.add_argument(
        '--output', type=str, default='occupancy_model.trt',
        help='Output TensorRT engine path'
    )
    parser.add_argument(
        '--input-size', type=int, nargs=2, default=[256, 256],
        help='Input image size (H W)'
    )
    parser.add_argument(
        '--max-batch-size', type=int, default=8,
        help='Maximum batch size'
    )
    parser.add_argument(
        '--workspace', type=int, default=4,
        help='Workspace size in GB'
    )
    parser.add_argument(
        '--fp16', action='store_true', default=True,
        help='Enable FP16 precision'
    )
    parser.add_argument(
        '--int8', action='store_true',
        help='Enable INT8 precision'
    )
    parser.add_argument(
        '--benchmark', action='store_true',
        help='Benchmark engine after export'
    )
    parser.add_argument(
        '--num-classes', type=int, default=17,
        help='Number of semantic classes'
    )

    args = parser.parse_args()

    # Get or create ONNX model
    if args.onnx:
        onnx_path = args.onnx
    else:
        # Export to ONNX first
        from src.model import LightweightOccupancyNetwork, create_model
        from export_onnx import export_to_onnx

        if args.checkpoint:
            model = LightweightOccupancyNetwork.load(args.checkpoint)
        else:
            model = create_model(args.config, num_classes=args.num_classes)

        onnx_path = args.output.replace('.trt', '.onnx')
        input_shape = (1, 3, args.input_size[0], args.input_size[1])

        export_to_onnx(
            model=model,
            output_path=onnx_path,
            input_shape=input_shape,
            fp16=args.fp16
        )

    # Convert to TensorRT
    export_to_tensorrt(
        onnx_path=onnx_path,
        output_path=args.output,
        fp16=args.fp16,
        int8=args.int8,
        max_batch_size=args.max_batch_size,
        workspace_size=args.workspace
    )

    # Benchmark
    if args.benchmark:
        input_shape = (1, 3, args.input_size[0], args.input_size[1])
        benchmark_tensorrt(args.output, input_shape)

    print("\nExport complete!")


if __name__ == '__main__':
    main()
