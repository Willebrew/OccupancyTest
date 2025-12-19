"""
Lightweight Backbone for Occupancy Network

This module implements efficient feature extraction using EfficientNet-style
architecture with Mobile Inverted Bottleneck (MBConv) blocks, depthwise
separable convolutions, and Squeeze-and-Excitation (SE) blocks.

Key Features:
- Depthwise separable convolutions for efficiency
- SE blocks for channel attention
- Feature Pyramid Network for multi-scale fusion
- Optional depth encoding for depth-aware features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict
import math


class SqueezeExcitation(nn.Module):
    """
    Squeeze-and-Excitation block for channel attention.

    Adaptively recalibrates channel-wise feature responses by explicitly
    modeling interdependencies between channels.

    Args:
        in_channels: Number of input channels
        reduction_ratio: Reduction ratio for the bottleneck (default: 4)
    """

    def __init__(self, in_channels: int, reduction_ratio: int = 4):
        super().__init__()
        reduced_channels = max(1, in_channels // reduction_ratio)

        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Conv2d(in_channels, reduced_channels, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(reduced_channels, in_channels, 1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.squeeze(x)
        scale = self.excitation(scale)
        return x * scale


class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise Separable Convolution block.

    Factorizes a standard convolution into a depthwise convolution
    followed by a pointwise convolution, significantly reducing
    computation while maintaining representational power.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Kernel size for depthwise convolution
        stride: Stride for depthwise convolution
        padding: Padding for depthwise convolution
        bias: Whether to use bias
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        bias: bool = False
    ):
        super().__init__()

        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=bias
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1,
            bias=bias
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class MBConvBlock(nn.Module):
    """
    Mobile Inverted Bottleneck Convolution (MBConv) block.

    The core building block of EfficientNet, consisting of:
    1. Expansion: 1x1 conv to expand channels
    2. Depthwise: 3x3 or 5x5 depthwise conv
    3. SE: Squeeze-and-excitation attention
    4. Projection: 1x1 conv to project back to output channels

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        expansion_ratio: Channel expansion ratio (default: 4)
        kernel_size: Kernel size for depthwise conv (default: 3)
        stride: Stride for depthwise conv (default: 1)
        se_ratio: SE reduction ratio (default: 4)
        drop_path_rate: Stochastic depth drop rate (default: 0.0)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expansion_ratio: int = 4,
        kernel_size: int = 3,
        stride: int = 1,
        se_ratio: int = 4,
        drop_path_rate: float = 0.0
    ):
        super().__init__()

        self.use_residual = (stride == 1 and in_channels == out_channels)
        expanded_channels = in_channels * expansion_ratio
        padding = (kernel_size - 1) // 2

        layers = []

        # Expansion phase (skip if expansion_ratio == 1)
        if expansion_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, expanded_channels, 1, bias=False),
                nn.BatchNorm2d(expanded_channels),
                nn.SiLU(inplace=True)
            ])

        # Depthwise convolution
        layers.extend([
            nn.Conv2d(
                expanded_channels, expanded_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=expanded_channels,
                bias=False
            ),
            nn.BatchNorm2d(expanded_channels),
            nn.SiLU(inplace=True)
        ])

        # Squeeze-and-excitation
        layers.append(SqueezeExcitation(expanded_channels, se_ratio))

        # Projection phase
        layers.extend([
            nn.Conv2d(expanded_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        ])

        self.block = nn.Sequential(*layers)

        # Stochastic depth (drop path)
        self.drop_path_rate = drop_path_rate
        if drop_path_rate > 0:
            self.drop_path = DropPath(drop_path_rate)
        else:
            self.drop_path = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)

        if self.use_residual:
            out = self.drop_path(out)
            out = out + x

        return out


class DropPath(nn.Module):
    """
    Stochastic Depth (Drop Path) regularization.

    Randomly drops entire residual branches during training,
    which improves regularization and allows training deeper networks.

    Args:
        drop_prob: Probability of dropping the path (default: 0.0)
    """

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x

        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()

        return x.div(keep_prob) * random_tensor


class LightweightBackbone(nn.Module):
    """
    Lightweight backbone for efficient feature extraction.

    EfficientNet-inspired architecture with configurable width and depth
    multipliers. Produces multi-scale feature maps for use with FPN.

    Args:
        in_channels: Number of input channels (default: 3 for RGB)
        width_multiplier: Scales the number of channels (default: 1.0)
        depth_multiplier: Scales the number of blocks (default: 1.0)
        drop_path_rate: Maximum stochastic depth rate (default: 0.2)
        out_indices: Indices of stages to output features (default: [1, 2, 3, 4])

    Output Feature Scales:
        - Stage 1: 1/4 resolution
        - Stage 2: 1/8 resolution
        - Stage 3: 1/16 resolution
        - Stage 4: 1/32 resolution
    """

    # Base channel counts for each stage
    BASE_CHANNELS = [16, 24, 40, 80, 112, 192, 320]
    # Number of blocks per stage
    BASE_DEPTHS = [1, 2, 2, 3, 3, 4, 1]
    # Expansion ratios per stage
    EXPANSION_RATIOS = [1, 6, 6, 6, 6, 6, 6]
    # Kernel sizes per stage
    KERNEL_SIZES = [3, 3, 5, 3, 5, 5, 3]
    # Strides per stage (determines resolution reduction)
    STRIDES = [1, 2, 2, 2, 1, 2, 1]

    def __init__(
        self,
        in_channels: int = 3,
        width_multiplier: float = 1.0,
        depth_multiplier: float = 1.0,
        drop_path_rate: float = 0.2,
        out_indices: List[int] = None
    ):
        super().__init__()

        if out_indices is None:
            out_indices = [1, 2, 3, 4]

        self.out_indices = out_indices
        self.width_multiplier = width_multiplier
        self.depth_multiplier = depth_multiplier

        # Scale channels and depths
        channels = [self._scale_channels(c, width_multiplier) for c in self.BASE_CHANNELS]
        depths = [self._scale_depth(d, depth_multiplier) for d in self.BASE_DEPTHS]

        # Store output channel counts for FPN
        self.out_channels = []

        # Stem: Initial convolution
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels[0], 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels[0]),
            nn.SiLU(inplace=True)
        )

        # Calculate total blocks for drop path rate scheduling
        total_blocks = sum(depths)
        block_idx = 0

        # Build stages
        self.stages = nn.ModuleList()
        in_ch = channels[0]

        for stage_idx, (out_ch, depth, exp_ratio, kernel_size, stride) in enumerate(
            zip(channels[1:], depths[1:], self.EXPANSION_RATIOS[1:],
                self.KERNEL_SIZES[1:], self.STRIDES[1:])
        ):
            blocks = []
            for block_i in range(depth):
                # Progressive drop path rate
                dpr = drop_path_rate * block_idx / total_blocks
                block_idx += 1

                blocks.append(MBConvBlock(
                    in_channels=in_ch if block_i == 0 else out_ch,
                    out_channels=out_ch,
                    expansion_ratio=exp_ratio,
                    kernel_size=kernel_size,
                    stride=stride if block_i == 0 else 1,
                    drop_path_rate=dpr
                ))

            self.stages.append(nn.Sequential(*blocks))

            if stage_idx in out_indices:
                self.out_channels.append(out_ch)

            in_ch = out_ch

        # Initialize weights
        self._init_weights()

    @staticmethod
    def _scale_channels(channels: int, multiplier: float) -> int:
        """Scale channels with rounding to nearest 8."""
        return int(math.ceil(channels * multiplier / 8) * 8)

    @staticmethod
    def _scale_depth(depth: int, multiplier: float) -> int:
        """Scale depth with rounding up."""
        return int(math.ceil(depth * multiplier))

    def _init_weights(self):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass extracting multi-scale features.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            Dictionary of feature maps at different scales:
            - 'p2': 1/4 resolution
            - 'p3': 1/8 resolution
            - 'p4': 1/16 resolution
            - 'p5': 1/32 resolution
        """
        features = {}

        x = self.stem(x)

        for stage_idx, stage in enumerate(self.stages):
            x = stage(x)
            if stage_idx in self.out_indices:
                # Use consistent naming (p2, p3, p4, p5)
                features[f'p{stage_idx + 2}'] = x

        return features

    def get_output_channels(self) -> List[int]:
        """Return the output channel counts for each feature level."""
        return self.out_channels


class LightweightFPN(nn.Module):
    """
    Lightweight Feature Pyramid Network for multi-scale feature fusion.

    Combines features from multiple backbone stages to create a unified
    multi-scale representation. Uses depthwise separable convolutions
    for efficiency.

    Args:
        in_channels_list: List of input channel counts from backbone
        out_channels: Number of output channels for all levels
        num_extra_levels: Number of extra FPN levels (default: 0)
    """

    def __init__(
        self,
        in_channels_list: List[int],
        out_channels: int = 128,
        num_extra_levels: int = 0
    ):
        super().__init__()

        self.out_channels = out_channels
        self.num_levels = len(in_channels_list)
        self.num_extra_levels = num_extra_levels

        # Lateral connections (1x1 conv for channel matching)
        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.SiLU(inplace=True)
            )
            for in_ch in in_channels_list
        ])

        # Output convolutions (3x3 depthwise separable)
        self.output_convs = nn.ModuleList([
            DepthwiseSeparableConv(out_channels, out_channels, 3, 1, 1)
            for _ in in_channels_list
        ])

        # Extra levels for larger receptive fields
        if num_extra_levels > 0:
            self.extra_convs = nn.ModuleList([
                DepthwiseSeparableConv(
                    out_channels if i == 0 else out_channels,
                    out_channels, 3, 2, 1
                )
                for i in range(num_extra_levels)
            ])

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass for FPN.

        Args:
            features: Dictionary of backbone features

        Returns:
            Dictionary of FPN features at all levels
        """
        # Sort features by key to ensure consistent order
        feature_keys = sorted(features.keys())
        feature_list = [features[k] for k in feature_keys]

        # Lateral connections
        laterals = [
            lateral_conv(f)
            for lateral_conv, f in zip(self.lateral_convs, feature_list)
        ]

        # Top-down pathway with feature fusion
        for i in range(self.num_levels - 2, -1, -1):
            # Upsample and add
            upsampled = F.interpolate(
                laterals[i + 1],
                size=laterals[i].shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            laterals[i] = laterals[i] + upsampled

        # Output convolutions
        outputs = {}
        for i, (output_conv, lateral) in enumerate(zip(self.output_convs, laterals)):
            outputs[feature_keys[i]] = output_conv(lateral)

        # Extra levels
        if self.num_extra_levels > 0:
            last_feature = outputs[feature_keys[-1]]
            for i, extra_conv in enumerate(self.extra_convs):
                last_feature = extra_conv(last_feature)
                outputs[f'p{self.num_levels + 2 + i}'] = last_feature

        return outputs


class DepthEncoder(nn.Module):
    """
    Optional depth encoding module for depth-aware features.

    Encodes depth information (from monocular depth estimation or sensor)
    and fuses it with image features for improved 3D understanding.

    Args:
        in_channels: Number of depth input channels (default: 1)
        out_channels: Number of output feature channels
        num_bins: Number of depth bins for discretization (default: 64)
        min_depth: Minimum depth value in meters (default: 0.1)
        max_depth: Maximum depth value in meters (default: 100.0)
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 64,
        num_bins: int = 64,
        min_depth: float = 0.1,
        max_depth: float = 100.0
    ):
        super().__init__()

        self.num_bins = num_bins
        self.min_depth = min_depth
        self.max_depth = max_depth

        # Create depth bins (log-spaced for better near-field resolution)
        self.register_buffer(
            'depth_bins',
            torch.logspace(
                math.log10(min_depth),
                math.log10(max_depth),
                num_bins
            )
        )

        # Encoder network
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),

            DepthwiseSeparableConv(32, 64, 3, 2, 1),
            DepthwiseSeparableConv(64, out_channels, 3, 1, 1)
        )

        # Depth discretization embedding
        self.depth_embedding = nn.Embedding(num_bins, out_channels)

    def discretize_depth(self, depth: torch.Tensor) -> torch.Tensor:
        """Convert continuous depth to bin indices."""
        # Clamp depth to valid range
        depth = depth.clamp(self.min_depth, self.max_depth)

        # Find nearest bin
        depth_expanded = depth.unsqueeze(-1)  # B, H, W, 1
        bins_expanded = self.depth_bins.view(1, 1, 1, -1)  # 1, 1, 1, num_bins

        # Compute absolute differences and find argmin
        diffs = torch.abs(depth_expanded - bins_expanded)
        bin_indices = torch.argmin(diffs, dim=-1)

        return bin_indices

    def forward(
        self,
        depth: torch.Tensor,
        return_embedding: bool = False
    ) -> torch.Tensor:
        """
        Encode depth information.

        Args:
            depth: Depth map tensor of shape (B, 1, H, W) or (B, H, W)
            return_embedding: Whether to return depth embeddings

        Returns:
            Encoded depth features
        """
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)

        # Continuous encoding
        features = self.encoder(depth)

        if return_embedding:
            # Discretized embedding
            bin_indices = self.discretize_depth(depth.squeeze(1))
            embeddings = self.depth_embedding(bin_indices)
            # Reshape for spatial compatibility
            embeddings = embeddings.permute(0, 3, 1, 2)
            # Downsample to match feature resolution
            embeddings = F.interpolate(
                embeddings,
                size=features.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            features = features + embeddings

        return features


class BackboneWithFPN(nn.Module):
    """
    Combined backbone with FPN for end-to-end feature extraction.

    Convenience wrapper that combines the lightweight backbone
    and FPN into a single module.

    Args:
        in_channels: Number of input channels
        fpn_channels: Number of FPN output channels
        width_multiplier: Backbone width multiplier
        depth_multiplier: Backbone depth multiplier
        drop_path_rate: Stochastic depth rate
        with_depth: Whether to include depth encoder
    """

    def __init__(
        self,
        in_channels: int = 3,
        fpn_channels: int = 128,
        width_multiplier: float = 1.0,
        depth_multiplier: float = 1.0,
        drop_path_rate: float = 0.2,
        with_depth: bool = False
    ):
        super().__init__()

        self.backbone = LightweightBackbone(
            in_channels=in_channels,
            width_multiplier=width_multiplier,
            depth_multiplier=depth_multiplier,
            drop_path_rate=drop_path_rate
        )

        self.fpn = LightweightFPN(
            in_channels_list=self.backbone.get_output_channels(),
            out_channels=fpn_channels
        )

        self.with_depth = with_depth
        if with_depth:
            self.depth_encoder = DepthEncoder(
                in_channels=1,
                out_channels=fpn_channels
            )

    @property
    def out_channels(self) -> int:
        """Return FPN output channels."""
        return self.fpn.out_channels

    def forward(
        self,
        x: torch.Tensor,
        depth: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Extract features from input image.

        Args:
            x: Input image tensor (B, 3, H, W)
            depth: Optional depth tensor (B, 1, H, W)

        Returns:
            Dictionary of FPN features
        """
        backbone_features = self.backbone(x)
        fpn_features = self.fpn(backbone_features)

        if self.with_depth and depth is not None:
            depth_features = self.depth_encoder(depth)
            # Add depth features to lowest FPN level
            fpn_features['p2'] = fpn_features['p2'] + F.interpolate(
                depth_features,
                size=fpn_features['p2'].shape[-2:],
                mode='bilinear',
                align_corners=False
            )

        return fpn_features


def create_backbone(
    config: str = 'base',
    in_channels: int = 3,
    fpn_channels: int = 128,
    with_depth: bool = False
) -> BackboneWithFPN:
    """
    Factory function to create backbone configurations.

    Args:
        config: Configuration name ('nano', 'tiny', 'base', 'large')
        in_channels: Number of input channels
        fpn_channels: Number of FPN output channels
        with_depth: Whether to include depth encoder

    Returns:
        Configured BackboneWithFPN model
    """
    configs = {
        'nano': {'width_multiplier': 0.5, 'depth_multiplier': 0.5},
        'tiny': {'width_multiplier': 0.75, 'depth_multiplier': 0.75},
        'base': {'width_multiplier': 1.0, 'depth_multiplier': 1.0},
        'large': {'width_multiplier': 1.5, 'depth_multiplier': 1.5}
    }

    if config not in configs:
        raise ValueError(f"Unknown config: {config}. Choose from {list(configs.keys())}")

    return BackboneWithFPN(
        in_channels=in_channels,
        fpn_channels=fpn_channels,
        with_depth=with_depth,
        **configs[config]
    )


if __name__ == '__main__':
    # Test backbone
    print("Testing LightweightBackbone...")
    backbone = LightweightBackbone(in_channels=3, width_multiplier=1.0)
    x = torch.randn(2, 3, 256, 256)
    features = backbone(x)

    print(f"Input shape: {x.shape}")
    for name, feat in features.items():
        print(f"  {name}: {feat.shape}")

    # Test FPN
    print("\nTesting LightweightFPN...")
    fpn = LightweightFPN(backbone.get_output_channels(), out_channels=128)
    fpn_features = fpn(features)

    for name, feat in fpn_features.items():
        print(f"  {name}: {feat.shape}")

    # Test combined
    print("\nTesting BackboneWithFPN...")
    model = create_backbone('base', fpn_channels=128, with_depth=True)
    depth = torch.randn(2, 1, 256, 256)
    combined_features = model(x, depth)

    for name, feat in combined_features.items():
        print(f"  {name}: {feat.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")
