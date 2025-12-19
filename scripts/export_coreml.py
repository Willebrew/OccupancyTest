#!/usr/bin/env python3
"""
Export Occupancy Network to Core ML Format

This script exports trained models to Core ML format for deployment
on Apple devices (iOS, macOS, watchOS, tvOS).

Usage:
    python export_coreml.py --checkpoint path/to/model.pt --output model.mlpackage
    python export_coreml.py --config tiny --output model.mlpackage
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.model import LightweightOccupancyNetwork, create_model


def export_to_coreml(
    model: torch.nn.Module,
    output_path: str,
    input_shape: tuple = (1, 3, 256, 256),
    quantize: str = 'float32',
    compute_units: str = 'ALL'
):
    """
    Export model to Core ML format.

    Args:
        model: PyTorch model to export
        output_path: Output .mlpackage path
        input_shape: Input tensor shape (B, C, H, W)
        quantize: Quantization mode ('float32', 'float16', 'int8')
        compute_units: Target compute units ('ALL', 'CPU_ONLY', 'CPU_AND_GPU', 'CPU_AND_NE')
    """
    try:
        import coremltools as ct
        from coremltools.converters.mil import Builder as mb
    except ImportError:
        print("Error: coremltools not installed")
        print("Install with: pip install coremltools")
        return None

    model.eval()

    # Set to fast inference mode
    if hasattr(model, 'set_inference_mode'):
        model.set_inference_mode('fast')

    device = 'cpu'  # CoreML conversion requires CPU
    model = model.to(device)

    print(f"Exporting model to Core ML: {output_path}")
    print(f"  Input shape: {input_shape}")
    print(f"  Quantization: {quantize}")
    print(f"  Compute units: {compute_units}")

    # Create wrapper for clean output
    class CoreMLWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            outputs = self.model(x)
            return outputs['occupancy'], outputs['semantic']

    wrapper = CoreMLWrapper(model)

    # Trace model
    dummy_input = torch.randn(input_shape)
    traced_model = torch.jit.trace(wrapper, dummy_input)

    # Convert to Core ML
    compute_unit_map = {
        'ALL': ct.ComputeUnit.ALL,
        'CPU_ONLY': ct.ComputeUnit.CPU_ONLY,
        'CPU_AND_GPU': ct.ComputeUnit.CPU_AND_GPU,
        'CPU_AND_NE': ct.ComputeUnit.CPU_AND_NE
    }

    mlmodel = ct.convert(
        traced_model,
        inputs=[
            ct.TensorType(
                name="image",
                shape=input_shape,
                dtype=float
            )
        ],
        outputs=[
            ct.TensorType(name="occupancy"),
            ct.TensorType(name="semantic")
        ],
        convert_to="mlprogram",
        compute_units=compute_unit_map.get(compute_units, ct.ComputeUnit.ALL),
        minimum_deployment_target=ct.target.iOS15
    )

    # Apply quantization
    if quantize == 'float16':
        mlmodel = ct.models.neural_network.quantization_utils.quantize_weights(
            mlmodel, nbits=16
        )
    elif quantize == 'int8':
        # Use palette quantization for int8
        op_config = ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric"
        )
        config = ct.optimize.coreml.OptimizationConfig(
            global_config=op_config
        )
        mlmodel = ct.optimize.coreml.linear_quantize_weights(mlmodel, config)

    # Add metadata
    mlmodel.author = "Occupancy Network"
    mlmodel.short_description = "Lightweight 3D Occupancy Prediction"
    mlmodel.version = "1.0"

    # Save
    mlmodel.save(output_path)

    print(f"\nExported to {output_path}")
    print(f"  File size: {sum(f.stat().st_size for f in Path(output_path).rglob('*') if f.is_file()) / 1024 / 1024:.2f} MB")

    return output_path


def verify_coreml_model(model_path: str, input_shape: tuple):
    """Verify Core ML model by running inference."""
    try:
        import coremltools as ct
        import numpy as np

        print("\nVerifying Core ML model...")

        mlmodel = ct.models.MLModel(model_path)

        # Create dummy input
        dummy_input = np.random.randn(*input_shape).astype(np.float32)

        # Run prediction
        result = mlmodel.predict({'image': dummy_input})

        print("Verification passed!")
        print(f"  Output keys: {list(result.keys())}")
        for key, value in result.items():
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

        return True
    except Exception as e:
        print(f"Verification failed: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Export Occupancy Network to Core ML")

    parser.add_argument(
        '--checkpoint', type=str,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--config', type=str, default='tiny',
        choices=['nano', 'tiny', 'base', 'large'],
        help='Model configuration (if no checkpoint)'
    )
    parser.add_argument(
        '--output', type=str, default='occupancy_model.mlpackage',
        help='Output .mlpackage path'
    )
    parser.add_argument(
        '--input-size', type=int, nargs=2, default=[256, 256],
        help='Input image size (H W)'
    )
    parser.add_argument(
        '--quantize', type=str, default='float32',
        choices=['float32', 'float16', 'int8'],
        help='Quantization mode'
    )
    parser.add_argument(
        '--compute-units', type=str, default='ALL',
        choices=['ALL', 'CPU_ONLY', 'CPU_AND_GPU', 'CPU_AND_NE'],
        help='Target compute units'
    )
    parser.add_argument(
        '--num-classes', type=int, default=17,
        help='Number of semantic classes'
    )
    parser.add_argument(
        '--verify', action='store_true',
        help='Verify model after export'
    )

    args = parser.parse_args()

    # Load model
    if args.checkpoint:
        print(f"Loading model from {args.checkpoint}")
        model = LightweightOccupancyNetwork.load(args.checkpoint)
    else:
        print(f"Creating {args.config} model")
        model = create_model(args.config, num_classes=args.num_classes)

    # Export
    input_shape = (1, 3, args.input_size[0], args.input_size[1])

    output_path = export_to_coreml(
        model=model,
        output_path=args.output,
        input_shape=input_shape,
        quantize=args.quantize,
        compute_units=args.compute_units
    )

    # Verify
    if args.verify and output_path:
        verify_coreml_model(output_path, input_shape)

    print("\nExport complete!")


if __name__ == '__main__':
    main()
