#!/usr/bin/env python3
"""
Export Occupancy Network to ONNX Format

This script exports trained models to ONNX format for deployment
with ONNX Runtime, TensorRT, or other inference engines.

Usage:
    python export_onnx.py --checkpoint path/to/model.pt --output model.onnx
    python export_onnx.py --config base --output model.onnx  # From config
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.onnx

from src.model import LightweightOccupancyNetwork, create_model


def export_to_onnx(
    model: torch.nn.Module,
    output_path: str,
    input_shape: tuple = (1, 3, 256, 256),
    opset_version: int = 14,
    dynamic_batch: bool = True,
    simplify: bool = True,
    fp16: bool = False
):
    """
    Export model to ONNX format.

    Args:
        model: PyTorch model to export
        output_path: Output ONNX file path
        input_shape: Input tensor shape (B, C, H, W)
        opset_version: ONNX opset version
        dynamic_batch: Allow dynamic batch size
        simplify: Simplify ONNX graph
        fp16: Export in FP16 precision
    """
    model.eval()

    # Set to fast inference mode for export
    if hasattr(model, 'set_inference_mode'):
        model.set_inference_mode('fast')

    device = next(model.parameters()).device
    dummy_input = torch.randn(input_shape, device=device)

    if fp16:
        model = model.half()
        dummy_input = dummy_input.half()

    # Dynamic axes for variable batch size
    dynamic_axes = None
    if dynamic_batch:
        dynamic_axes = {
            'input': {0: 'batch_size'},
            'occupancy': {0: 'batch_size'},
            'semantic': {0: 'batch_size'}
        }

    print(f"Exporting model to {output_path}")
    print(f"  Input shape: {input_shape}")
    print(f"  Opset version: {opset_version}")
    print(f"  Dynamic batch: {dynamic_batch}")
    print(f"  FP16: {fp16}")

    # Create wrapper for clean outputs
    class ONNXWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            outputs = self.model(x)
            return outputs['occupancy'], outputs['semantic']

    wrapper = ONNXWrapper(model)

    torch.onnx.export(
        wrapper,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['occupancy', 'semantic'],
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
        export_params=True
    )

    print(f"Exported to {output_path}")

    # Simplify if requested
    if simplify:
        try:
            import onnx
            from onnxsim import simplify as onnx_simplify

            print("Simplifying ONNX model...")
            model_onnx = onnx.load(output_path)
            model_onnx, check = onnx_simplify(model_onnx)
            onnx.save(model_onnx, output_path)
            print("Simplification complete")
        except ImportError:
            print("Warning: onnx-simplifier not installed, skipping simplification")
        except Exception as e:
            print(f"Warning: Simplification failed: {e}")

    # Verify export
    try:
        import onnx
        model_onnx = onnx.load(output_path)
        onnx.checker.check_model(model_onnx)
        print("ONNX model verification passed")

        # Print model info
        print(f"\nModel info:")
        print(f"  Inputs: {[i.name for i in model_onnx.graph.input]}")
        print(f"  Outputs: {[o.name for o in model_onnx.graph.output]}")
        print(f"  File size: {Path(output_path).stat().st_size / 1024 / 1024:.2f} MB")
    except ImportError:
        print("Warning: onnx not installed, skipping verification")

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export Occupancy Network to ONNX")

    parser.add_argument(
        '--checkpoint', type=str,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--config', type=str, default='base',
        choices=['nano', 'tiny', 'base', 'large'],
        help='Model configuration (if no checkpoint)'
    )
    parser.add_argument(
        '--output', type=str, default='occupancy_model.onnx',
        help='Output ONNX file path'
    )
    parser.add_argument(
        '--input-size', type=int, nargs=2, default=[256, 256],
        help='Input image size (H W)'
    )
    parser.add_argument(
        '--batch-size', type=int, default=1,
        help='Batch size for export'
    )
    parser.add_argument(
        '--opset', type=int, default=14,
        help='ONNX opset version'
    )
    parser.add_argument(
        '--no-dynamic', action='store_true',
        help='Disable dynamic batch size'
    )
    parser.add_argument(
        '--no-simplify', action='store_true',
        help='Disable ONNX simplification'
    )
    parser.add_argument(
        '--fp16', action='store_true',
        help='Export in FP16 precision'
    )
    parser.add_argument(
        '--num-classes', type=int, default=17,
        help='Number of semantic classes'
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
    input_shape = (args.batch_size, 3, args.input_size[0], args.input_size[1])

    export_to_onnx(
        model=model,
        output_path=args.output,
        input_shape=input_shape,
        opset_version=args.opset,
        dynamic_batch=not args.no_dynamic,
        simplify=not args.no_simplify,
        fp16=args.fp16
    )

    print("\nExport complete!")


if __name__ == '__main__':
    main()
