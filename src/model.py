"""
Complete Lightweight Occupancy Network Model

This module provides the full end-to-end occupancy prediction model,
combining the backbone, FPN, and occupancy head into a unified architecture.

Key Features:
- Factory function with 4 model sizes (nano, tiny, base, large)
- Switchable inference modes (fast, balanced, accurate)
- Support for monocular and multi-camera inputs
- Export-friendly design for TensorRT, CoreML, and ONNX
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import json
from pathlib import Path

from .backbone import BackboneWithFPN, create_backbone
from .occupancy_head import OccupancyHead, MultiCameraOccupancyHead, MultiScaleAggregator


# Model configurations
MODEL_CONFIGS = {
    'nano': {
        'description': 'Ultra-lightweight for edge devices (~1M params)',
        'backbone': {
            'width_multiplier': 0.5,
            'depth_multiplier': 0.5,
        },
        'fpn_channels': 64,
        'head': {
            'hidden_channels': 32,
            'coarse_voxel_size': (8, 32, 32),
            'fine_voxel_size': (16, 64, 64),
            'num_depth_bins': 32,
            'refine_boundaries': False,  # Skip for speed
        }
    },
    'tiny': {
        'description': 'Mobile-optimized (~3M params)',
        'backbone': {
            'width_multiplier': 0.75,
            'depth_multiplier': 0.75,
        },
        'fpn_channels': 96,
        'head': {
            'hidden_channels': 48,
            'coarse_voxel_size': (16, 64, 64),
            'fine_voxel_size': (32, 128, 128),
            'num_depth_bins': 48,
            'refine_boundaries': True,
        }
    },
    'base': {
        'description': 'Balanced accuracy/speed (~8M params, recommended)',
        'backbone': {
            'width_multiplier': 1.0,
            'depth_multiplier': 1.0,
        },
        'fpn_channels': 128,
        'head': {
            'hidden_channels': 64,
            'coarse_voxel_size': (16, 64, 64),
            'fine_voxel_size': (32, 128, 128),
            'num_depth_bins': 64,
            'refine_boundaries': True,
        }
    },
    'large': {
        'description': 'Maximum accuracy (~15M params)',
        'backbone': {
            'width_multiplier': 1.5,
            'depth_multiplier': 1.5,
        },
        'fpn_channels': 192,
        'head': {
            'hidden_channels': 96,
            'coarse_voxel_size': (16, 64, 64),
            'fine_voxel_size': (32, 128, 128),
            'num_depth_bins': 80,
            'refine_boundaries': True,
        }
    }
}


class LightweightOccupancyNetwork(nn.Module):
    """
    Complete end-to-end lightweight occupancy prediction network.

    Combines a lightweight EfficientNet-style backbone, Feature Pyramid Network,
    and coarse-to-fine occupancy prediction head.

    Args:
        in_channels: Number of input channels (3 for RGB)
        num_classes: Number of semantic classes (including empty/free space)
        backbone_config: Backbone configuration dict
        fpn_channels: FPN output channels
        head_config: Occupancy head configuration dict
        with_depth: Whether to include depth encoder
        depth_range: (min, max) depth in meters

    Example:
        >>> model = LightweightOccupancyNetwork(
        ...     num_classes=17,
        ...     fpn_channels=128
        ... )
        >>> x = torch.randn(1, 3, 256, 256)
        >>> outputs = model(x)
        >>> print(outputs['semantic'].shape)  # (1, 17, 32, 128, 128)
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 17,
        backbone_config: Optional[Dict] = None,
        fpn_channels: int = 128,
        head_config: Optional[Dict] = None,
        with_depth: bool = False,
        depth_range: Tuple[float, float] = (0.1, 50.0)
    ):
        super().__init__()

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.fpn_channels = fpn_channels
        self.with_depth = with_depth

        # Default configs
        if backbone_config is None:
            backbone_config = MODEL_CONFIGS['base']['backbone']
        if head_config is None:
            head_config = MODEL_CONFIGS['base']['head']

        # Backbone + FPN
        self.backbone = BackboneWithFPN(
            in_channels=in_channels,
            fpn_channels=fpn_channels,
            width_multiplier=backbone_config.get('width_multiplier', 1.0),
            depth_multiplier=backbone_config.get('depth_multiplier', 1.0),
            drop_path_rate=backbone_config.get('drop_path_rate', 0.2),
            with_depth=with_depth
        )

        # Multi-scale feature aggregator
        # FPN outputs 4 levels (p2, p3, p4, p5) all with fpn_channels
        self.aggregator = MultiScaleAggregator(
            in_channels=[fpn_channels] * 4,
            out_channels=fpn_channels
        )

        # Occupancy head
        self.head = OccupancyHead(
            in_channels=fpn_channels,
            hidden_channels=head_config.get('hidden_channels', 64),
            num_classes=num_classes,
            coarse_voxel_size=head_config.get('coarse_voxel_size', (16, 64, 64)),
            fine_voxel_size=head_config.get('fine_voxel_size', (32, 128, 128)),
            depth_range=depth_range,
            num_depth_bins=head_config.get('num_depth_bins', 64),
            boundary_threshold=head_config.get('boundary_threshold', 0.3),
            refine_boundaries=head_config.get('refine_boundaries', True)
        )

        # Store config for export
        self.config = {
            'in_channels': in_channels,
            'num_classes': num_classes,
            'backbone_config': backbone_config,
            'fpn_channels': fpn_channels,
            'head_config': head_config,
            'with_depth': with_depth,
            'depth_range': depth_range
        }

        # Default inference mode
        self._inference_mode = 'balanced'

    @property
    def inference_mode(self) -> str:
        """Current inference mode."""
        return self._inference_mode

    def set_inference_mode(self, mode: str):
        """
        Set inference mode.

        Args:
            mode: 'fast' - coarse only, maximum speed
                  'balanced' - selective refinement, good tradeoff
                  'accurate' - full refinement, best quality
        """
        valid_modes = ['fast', 'balanced', 'accurate']
        if mode not in valid_modes:
            raise ValueError(f"Invalid mode: {mode}. Choose from {valid_modes}")
        self._inference_mode = mode

    def forward(
        self,
        x: torch.Tensor,
        depth: Optional[torch.Tensor] = None,
        camera_intrinsics: Optional[torch.Tensor] = None,
        return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input image tensor (B, 3, H, W)
            depth: Optional depth map (B, 1, H, W)
            camera_intrinsics: Optional camera matrix (B, 3, 3)
            return_features: Whether to return intermediate features

        Returns:
            Dictionary containing:
            - 'occupancy': Binary occupancy logits
            - 'semantic': Semantic class logits
            - 'coarse_occupancy': Coarse-level occupancy
            - 'coarse_semantic': Coarse-level semantics
            - Additional keys depending on inference mode
        """
        # Extract features
        if self.with_depth and depth is not None:
            fpn_features = self.backbone(x, depth)
        else:
            fpn_features = self.backbone(x)

        # Aggregate multi-scale features
        aggregated = self.aggregator(fpn_features)

        # Predict occupancy
        outputs = self.head(
            aggregated,
            camera_intrinsics=camera_intrinsics,
            inference_mode=self._inference_mode
        )

        if return_features:
            outputs['fpn_features'] = fpn_features
            outputs['aggregated_features'] = aggregated

        return outputs

    def get_parameter_count(self) -> Dict[str, int]:
        """Return parameter counts by component."""
        counts = {
            'backbone': sum(p.numel() for p in self.backbone.parameters()),
            'aggregator': sum(p.numel() for p in self.aggregator.parameters()),
            'head': sum(p.numel() for p in self.head.parameters()),
        }
        counts['total'] = sum(counts.values())
        return counts

    def freeze_backbone(self):
        """Freeze backbone parameters for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    @torch.jit.export
    def forward_coarse_only(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        JIT-exportable fast forward (coarse only).

        Args:
            x: Input image (B, 3, H, W)

        Returns:
            Tuple of (occupancy, semantic) tensors
        """
        old_mode = self._inference_mode
        self._inference_mode = 'fast'

        fpn_features = self.backbone(x)
        aggregated = self.aggregator(fpn_features)
        outputs = self.head(aggregated, inference_mode='fast')

        self._inference_mode = old_mode

        return outputs['occupancy'], outputs['semantic']

    def save(self, path: Union[str, Path]):
        """
        Save model checkpoint with config.

        Args:
            path: Save path
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            'config': self.config,
            'state_dict': self.state_dict(),
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path: Union[str, Path], device: str = 'cpu') -> 'LightweightOccupancyNetwork':
        """
        Load model from checkpoint.

        Args:
            path: Checkpoint path
            device: Device to load to

        Returns:
            Loaded model
        """
        checkpoint = torch.load(path, map_location=device, weights_only=False)

        model = cls(**checkpoint['config'])
        model.load_state_dict(checkpoint['state_dict'])
        model.to(device)

        return model

    def export_onnx(
        self,
        path: Union[str, Path],
        input_shape: Tuple[int, int, int, int] = (1, 3, 256, 256),
        opset_version: int = 14,
        dynamic_batch: bool = True
    ):
        """
        Export model to ONNX format.

        Args:
            path: Output path
            input_shape: Input tensor shape (B, C, H, W)
            opset_version: ONNX opset version
            dynamic_batch: Whether to allow dynamic batch size
        """
        self.eval()
        old_mode = self._inference_mode
        self._inference_mode = 'fast'  # Use fast mode for export

        dummy_input = torch.randn(input_shape, device=next(self.parameters()).device)

        dynamic_axes = {}
        if dynamic_batch:
            dynamic_axes = {
                'input': {0: 'batch_size'},
                'occupancy': {0: 'batch_size'},
                'semantic': {0: 'batch_size'}
            }

        torch.onnx.export(
            self,
            dummy_input,
            str(path),
            input_names=['input'],
            output_names=['occupancy', 'semantic'],
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True
        )

        self._inference_mode = old_mode


class MultiCameraOccupancyNetwork(nn.Module):
    """
    Multi-camera occupancy network for surround-view perception.

    Processes multiple camera views and fuses them into a unified
    BEV occupancy representation.

    Args:
        num_cameras: Number of camera views
        in_channels: Input channels per camera
        num_classes: Number of semantic classes
        fpn_channels: FPN output channels
        voxel_size: Output voxel dimensions
        share_backbone: Whether to share backbone across cameras
    """

    def __init__(
        self,
        num_cameras: int = 6,
        in_channels: int = 3,
        num_classes: int = 17,
        fpn_channels: int = 128,
        voxel_size: Tuple[int, int, int] = (16, 200, 200),
        share_backbone: bool = True,
        backbone_config: Optional[Dict] = None
    ):
        super().__init__()

        self.num_cameras = num_cameras
        self.share_backbone = share_backbone

        if backbone_config is None:
            backbone_config = MODEL_CONFIGS['base']['backbone']

        # Backbone(s)
        if share_backbone:
            self.backbone = BackboneWithFPN(
                in_channels=in_channels,
                fpn_channels=fpn_channels,
                **backbone_config
            )
        else:
            self.backbones = nn.ModuleList([
                BackboneWithFPN(
                    in_channels=in_channels,
                    fpn_channels=fpn_channels,
                    **backbone_config
                )
                for _ in range(num_cameras)
            ])

        # Per-camera aggregator
        self.aggregators = nn.ModuleList([
            MultiScaleAggregator(
                in_channels=[fpn_channels] * 4,
                out_channels=fpn_channels
            )
            for _ in range(num_cameras)
        ])

        # Multi-camera occupancy head
        self.head = MultiCameraOccupancyHead(
            in_channels=fpn_channels,
            hidden_channels=64,
            num_classes=num_classes,
            num_cameras=num_cameras,
            voxel_size=voxel_size
        )

    def forward(
        self,
        images: List[torch.Tensor],
        camera_intrinsics: Optional[List[torch.Tensor]] = None,
        camera_extrinsics: Optional[List[torch.Tensor]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Process multi-camera inputs.

        Args:
            images: List of camera images [(B, 3, H, W), ...]
            camera_intrinsics: Optional list of intrinsic matrices
            camera_extrinsics: Optional list of extrinsic matrices

        Returns:
            Unified occupancy predictions
        """
        assert len(images) == self.num_cameras

        # Extract features for each camera
        camera_features = []
        for i, img in enumerate(images):
            if self.share_backbone:
                fpn_feat = self.backbone(img)
            else:
                fpn_feat = self.backbones[i](img)

            agg_feat = self.aggregators[i](fpn_feat)
            camera_features.append(agg_feat)

        # Multi-camera fusion and prediction
        outputs = self.head(
            camera_features,
            camera_intrinsics=camera_intrinsics,
            camera_extrinsics=camera_extrinsics
        )

        return outputs


def create_model(
    config: str = 'base',
    num_classes: int = 17,
    in_channels: int = 3,
    with_depth: bool = False,
    pretrained: bool = False,
    checkpoint_path: Optional[str] = None
) -> LightweightOccupancyNetwork:
    """
    Factory function to create occupancy network with preset configurations.

    Available configurations:
    - 'nano': ~1M params, for edge devices (Raspberry Pi, low-end mobile)
    - 'tiny': ~3M params, for mobile devices
    - 'base': ~8M params, balanced accuracy/speed (recommended)
    - 'large': ~15M params, maximum accuracy

    Args:
        config: Configuration name
        num_classes: Number of semantic classes
        in_channels: Input image channels
        with_depth: Whether to use depth input
        pretrained: Whether to load pretrained weights
        checkpoint_path: Optional path to custom checkpoint

    Returns:
        Configured LightweightOccupancyNetwork

    Example:
        >>> model = create_model('base', num_classes=17)
        >>> print(model.get_parameter_count())
    """
    if config not in MODEL_CONFIGS:
        raise ValueError(f"Unknown config: {config}. Available: {list(MODEL_CONFIGS.keys())}")

    cfg = MODEL_CONFIGS[config]

    model = LightweightOccupancyNetwork(
        in_channels=in_channels,
        num_classes=num_classes,
        backbone_config=cfg['backbone'],
        fpn_channels=cfg['fpn_channels'],
        head_config=cfg['head'],
        with_depth=with_depth
    )

    if checkpoint_path is not None:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
    elif pretrained:
        # TODO: Add pretrained weight loading from remote
        raise NotImplementedError("Pretrained weights not yet available")

    return model


def create_multi_camera_model(
    config: str = 'base',
    num_cameras: int = 6,
    num_classes: int = 17,
    voxel_size: Tuple[int, int, int] = (16, 200, 200)
) -> MultiCameraOccupancyNetwork:
    """
    Factory function for multi-camera occupancy network.

    Args:
        config: Backbone configuration name
        num_cameras: Number of camera views
        num_classes: Number of semantic classes
        voxel_size: Output voxel dimensions

    Returns:
        Configured MultiCameraOccupancyNetwork
    """
    if config not in MODEL_CONFIGS:
        raise ValueError(f"Unknown config: {config}. Available: {list(MODEL_CONFIGS.keys())}")

    cfg = MODEL_CONFIGS[config]

    return MultiCameraOccupancyNetwork(
        num_cameras=num_cameras,
        num_classes=num_classes,
        fpn_channels=cfg['fpn_channels'],
        voxel_size=voxel_size,
        backbone_config=cfg['backbone']
    )


def list_configs() -> Dict[str, str]:
    """List available model configurations with descriptions."""
    return {name: cfg['description'] for name, cfg in MODEL_CONFIGS.items()}


if __name__ == '__main__':
    import time

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing on device: {device}")

    # Test all configurations
    for config_name in ['nano', 'tiny', 'base', 'large']:
        print(f"\n{'='*60}")
        print(f"Testing {config_name} configuration")
        print(f"{'='*60}")

        model = create_model(config_name, num_classes=17)
        model = model.to(device)
        model.eval()

        # Parameter count
        param_counts = model.get_parameter_count()
        print(f"Parameters:")
        for component, count in param_counts.items():
            print(f"  {component}: {count:,}")

        # Test inference
        x = torch.randn(1, 3, 256, 256).to(device)

        # Warmup
        with torch.no_grad():
            for _ in range(3):
                _ = model(x)

        # Benchmark different modes
        for mode in ['fast', 'balanced', 'accurate']:
            model.set_inference_mode(mode)

            # If mode requires refinement but it's disabled, skip
            if mode != 'fast' and not model.head.refine_boundaries:
                continue

            with torch.no_grad():
                start = time.time()
                n_runs = 10
                for _ in range(n_runs):
                    outputs = model(x)
                elapsed = (time.time() - start) / n_runs * 1000

            occ_shape = outputs['occupancy'].shape
            sem_shape = outputs['semantic'].shape

            print(f"\n  Mode: {mode}")
            print(f"    Latency: {elapsed:.2f} ms")
            print(f"    FPS: {1000/elapsed:.1f}")
            print(f"    Occupancy output: {occ_shape}")
            print(f"    Semantic output: {sem_shape}")

    # Test multi-camera model
    print(f"\n{'='*60}")
    print("Testing MultiCameraOccupancyNetwork")
    print(f"{'='*60}")

    multi_model = create_multi_camera_model(
        'tiny',
        num_cameras=6,
        num_classes=17,
        voxel_size=(16, 100, 100)
    ).to(device)
    multi_model.eval()

    # Multi-camera input
    images = [torch.randn(1, 3, 128, 128).to(device) for _ in range(6)]

    with torch.no_grad():
        multi_outputs = multi_model(images)

    print(f"Multi-camera occupancy: {multi_outputs['occupancy'].shape}")
    print(f"Multi-camera semantic: {multi_outputs['semantic'].shape}")

    total_params = sum(p.numel() for p in multi_model.parameters())
    print(f"Total parameters: {total_params:,}")

    print("\nAll tests passed!")
