#!/usr/bin/env python3
"""
Benchmark Occupancy Network Performance

This script benchmarks model performance across different configurations,
input sizes, and inference modes. Reports latency, throughput, and memory usage.

Usage:
    python benchmark.py --config base --device cuda
    python benchmark.py --all-configs --device cuda
    python benchmark.py --checkpoint path/to/model.pt --device mps
"""

import argparse
import sys
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import json

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn

from src.model import create_model, LightweightOccupancyNetwork


class BenchmarkResult:
    """Container for benchmark results."""

    def __init__(
        self,
        config: str,
        input_size: Tuple[int, int],
        batch_size: int,
        device: str,
        inference_mode: str
    ):
        self.config = config
        self.input_size = input_size
        self.batch_size = batch_size
        self.device = device
        self.inference_mode = inference_mode

        self.latency_ms: float = 0.0
        self.throughput_fps: float = 0.0
        self.memory_mb: float = 0.0
        self.params: int = 0
        self.flops: int = 0

    def to_dict(self) -> Dict:
        return {
            'config': self.config,
            'input_size': list(self.input_size),
            'batch_size': self.batch_size,
            'device': self.device,
            'inference_mode': self.inference_mode,
            'latency_ms': round(self.latency_ms, 2),
            'throughput_fps': round(self.throughput_fps, 1),
            'memory_mb': round(self.memory_mb, 1),
            'params': self.params,
            'params_m': round(self.params / 1e6, 2)
        }

    def __str__(self) -> str:
        return (
            f"{self.config:8s} | "
            f"{self.input_size[0]:4d}x{self.input_size[1]:<4d} | "
            f"B={self.batch_size:<2d} | "
            f"{self.inference_mode:8s} | "
            f"{self.latency_ms:7.2f} ms | "
            f"{self.throughput_fps:7.1f} FPS | "
            f"{self.memory_mb:7.1f} MB | "
            f"{self.params/1e6:5.2f}M params"
        )


def get_device(device_str: str) -> torch.device:
    """Get torch device from string."""
    if device_str == 'cuda' and torch.cuda.is_available():
        return torch.device('cuda')
    elif device_str == 'mps' and torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def get_memory_usage(device: torch.device) -> float:
    """Get current GPU memory usage in MB."""
    if device.type == 'cuda':
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 1024 / 1024
    elif device.type == 'mps':
        # MPS doesn't have direct memory query
        return 0.0
    else:
        return 0.0


def reset_memory(device: torch.device):
    """Reset memory tracking."""
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def benchmark_model(
    model: nn.Module,
    device: torch.device,
    input_size: Tuple[int, int] = (256, 256),
    batch_size: int = 1,
    warmup_runs: int = 20,
    benchmark_runs: int = 100,
    inference_mode: str = 'balanced'
) -> BenchmarkResult:
    """
    Benchmark a model's inference performance.

    Args:
        model: Model to benchmark
        device: Device to run on
        input_size: Input image size (H, W)
        batch_size: Batch size
        warmup_runs: Number of warmup iterations
        benchmark_runs: Number of benchmark iterations
        inference_mode: Model inference mode

    Returns:
        BenchmarkResult with timing statistics
    """
    model = model.to(device)
    model.eval()

    if hasattr(model, 'set_inference_mode'):
        model.set_inference_mode(inference_mode)

    # Create dummy input
    dummy_input = torch.randn(batch_size, 3, *input_size, device=device)

    # Get config name
    config_name = getattr(model, '_config_name', 'unknown')

    result = BenchmarkResult(
        config=config_name,
        input_size=input_size,
        batch_size=batch_size,
        device=str(device),
        inference_mode=inference_mode
    )

    # Count parameters
    result.params = sum(p.numel() for p in model.parameters())

    # Reset memory tracking
    reset_memory(device)

    # Warmup
    print(f"  Warming up ({warmup_runs} runs)...")
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_input)

    # Synchronize before timing
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elif device.type == 'mps':
        torch.mps.synchronize()

    # Benchmark
    print(f"  Benchmarking ({benchmark_runs} runs)...")
    latencies = []

    with torch.no_grad():
        for _ in range(benchmark_runs):
            start = time.perf_counter()
            _ = model(dummy_input)

            # Synchronize
            if device.type == 'cuda':
                torch.cuda.synchronize()
            elif device.type == 'mps':
                torch.mps.synchronize()

            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # Convert to ms

    # Compute statistics
    latencies.sort()
    # Remove outliers (top and bottom 5%)
    trim = max(1, len(latencies) // 20)
    latencies = latencies[trim:-trim]

    result.latency_ms = sum(latencies) / len(latencies)
    result.throughput_fps = 1000.0 / result.latency_ms * batch_size
    result.memory_mb = get_memory_usage(device)

    return result


def benchmark_all_configs(
    device: torch.device,
    input_sizes: List[Tuple[int, int]] = None,
    batch_sizes: List[int] = None,
    inference_modes: List[str] = None,
    num_classes: int = 17
) -> List[BenchmarkResult]:
    """
    Benchmark all model configurations.

    Args:
        device: Device to run on
        input_sizes: List of input sizes to test
        batch_sizes: List of batch sizes to test
        inference_modes: List of inference modes to test
        num_classes: Number of semantic classes

    Returns:
        List of BenchmarkResult objects
    """
    if input_sizes is None:
        input_sizes = [(256, 256)]
    if batch_sizes is None:
        batch_sizes = [1]
    if inference_modes is None:
        inference_modes = ['fast', 'balanced']

    configs = ['nano', 'tiny', 'base', 'large']
    results = []

    for config in configs:
        print(f"\n{'='*60}")
        print(f"Benchmarking {config} configuration")
        print(f"{'='*60}")

        model = create_model(config, num_classes=num_classes)
        model._config_name = config

        for input_size in input_sizes:
            for batch_size in batch_sizes:
                for mode in inference_modes:
                    # Skip refinement modes for nano (no refinement)
                    if config == 'nano' and mode != 'fast':
                        continue

                    print(f"\n  Input: {input_size}, Batch: {batch_size}, Mode: {mode}")

                    try:
                        result = benchmark_model(
                            model, device,
                            input_size=input_size,
                            batch_size=batch_size,
                            inference_mode=mode
                        )
                        results.append(result)
                        print(f"  Result: {result.latency_ms:.2f} ms, {result.throughput_fps:.1f} FPS")
                    except RuntimeError as e:
                        print(f"  Error: {e}")

                    # Clear cache
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()

        # Delete model to free memory
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    return results


def print_results_table(results: List[BenchmarkResult]):
    """Print results in a formatted table."""
    print("\n" + "=" * 100)
    print("BENCHMARK RESULTS")
    print("=" * 100)
    print(
        f"{'Config':8s} | {'Size':11s} | {'Batch':5s} | {'Mode':8s} | "
        f"{'Latency':9s} | {'FPS':9s} | {'Memory':9s} | {'Params':12s}"
    )
    print("-" * 100)

    for result in results:
        print(result)

    print("=" * 100)


def save_results(results: List[BenchmarkResult], output_path: str):
    """Save results to JSON file."""
    data = {
        'results': [r.to_dict() for r in results],
        'summary': {
            'fastest_fps': max(r.throughput_fps for r in results),
            'lowest_latency_ms': min(r.latency_ms for r in results),
            'smallest_params': min(r.params for r in results),
        }
    }

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)

    print(f"\nResults saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Occupancy Network")

    parser.add_argument(
        '--config', type=str, default=None,
        choices=['nano', 'tiny', 'base', 'large'],
        help='Model configuration to benchmark'
    )
    parser.add_argument(
        '--checkpoint', type=str,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--all-configs', action='store_true',
        help='Benchmark all configurations'
    )
    parser.add_argument(
        '--device', type=str, default='cuda',
        choices=['cuda', 'mps', 'cpu'],
        help='Device to run on'
    )
    parser.add_argument(
        '--input-sizes', type=int, nargs='+', default=[256],
        help='Input sizes to test (e.g., 192 256 320)'
    )
    parser.add_argument(
        '--batch-sizes', type=int, nargs='+', default=[1],
        help='Batch sizes to test'
    )
    parser.add_argument(
        '--modes', type=str, nargs='+', default=['fast', 'balanced'],
        choices=['fast', 'balanced', 'accurate'],
        help='Inference modes to test'
    )
    parser.add_argument(
        '--warmup', type=int, default=20,
        help='Warmup iterations'
    )
    parser.add_argument(
        '--runs', type=int, default=100,
        help='Benchmark iterations'
    )
    parser.add_argument(
        '--output', type=str,
        help='Output JSON file for results'
    )
    parser.add_argument(
        '--num-classes', type=int, default=17,
        help='Number of semantic classes'
    )

    args = parser.parse_args()

    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Convert input sizes to tuples
    input_sizes = [(s, s) for s in args.input_sizes]

    if args.all_configs:
        # Benchmark all configurations
        results = benchmark_all_configs(
            device=device,
            input_sizes=input_sizes,
            batch_sizes=args.batch_sizes,
            inference_modes=args.modes,
            num_classes=args.num_classes
        )
    else:
        # Benchmark single model
        if args.checkpoint:
            model = LightweightOccupancyNetwork.load(args.checkpoint)
            model._config_name = 'checkpoint'
        else:
            config = args.config or 'base'
            model = create_model(config, num_classes=args.num_classes)
            model._config_name = config

        results = []
        for input_size in input_sizes:
            for batch_size in args.batch_sizes:
                for mode in args.modes:
                    print(f"\nBenchmarking: {input_size}, batch={batch_size}, mode={mode}")

                    result = benchmark_model(
                        model, device,
                        input_size=input_size,
                        batch_size=batch_size,
                        warmup_runs=args.warmup,
                        benchmark_runs=args.runs,
                        inference_mode=mode
                    )
                    results.append(result)

    # Print results
    print_results_table(results)

    # Save results
    if args.output:
        save_results(results, args.output)

    # Print summary
    print("\nSummary:")
    print(f"  Fastest: {max(r.throughput_fps for r in results):.1f} FPS")
    print(f"  Lowest latency: {min(r.latency_ms for r in results):.2f} ms")


if __name__ == '__main__':
    main()
