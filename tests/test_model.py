"""
Tests for Occupancy Network Model Components

Run with: pytest tests/test_model.py -v
"""

import pytest
import torch
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backbone import (
    LightweightBackbone,
    LightweightFPN,
    BackboneWithFPN,
    DepthEncoder,
    create_backbone
)
from src.occupancy_head import (
    View2DTo3D,
    CoarseOccupancyHead,
    FineOccupancyHead,
    OccupancyHead
)
from src.model import (
    LightweightOccupancyNetwork,
    create_model,
    list_configs
)
from src.losses import (
    FocalLoss,
    SemanticFocalLoss,
    DiceLoss,
    HierarchicalOccupancyLoss
)
from src.distillation import (
    OccupancyDistillationLoss,
    AttentionTransfer
)


class TestBackbone:
    """Tests for backbone components."""

    def test_lightweight_backbone_output_shape(self):
        """Test backbone produces correct output shapes."""
        backbone = LightweightBackbone(in_channels=3, width_multiplier=1.0)
        x = torch.randn(2, 3, 256, 256)

        features = backbone(x)

        assert len(features) == 4
        assert 'p2' in features
        assert 'p3' in features
        assert 'p4' in features
        assert 'p5' in features

        # Check spatial dimensions decrease
        prev_size = None
        for key in ['p2', 'p3', 'p4', 'p5']:
            feat = features[key]
            if prev_size is not None:
                assert feat.shape[-1] <= prev_size
            prev_size = feat.shape[-1]

    def test_backbone_different_widths(self):
        """Test backbone with different width multipliers."""
        for width in [0.5, 0.75, 1.0, 1.5]:
            backbone = LightweightBackbone(width_multiplier=width)
            x = torch.randn(1, 3, 128, 128)
            features = backbone(x)
            assert len(features) == 4

    def test_fpn_output_channels(self):
        """Test FPN produces consistent output channels."""
        backbone = LightweightBackbone()
        fpn = LightweightFPN(backbone.get_output_channels(), out_channels=128)

        x = torch.randn(2, 3, 256, 256)
        backbone_features = backbone(x)
        fpn_features = fpn(backbone_features)

        for key, feat in fpn_features.items():
            assert feat.shape[1] == 128, f"Expected 128 channels for {key}"

    def test_depth_encoder(self):
        """Test depth encoder."""
        encoder = DepthEncoder(in_channels=1, out_channels=64)
        depth = torch.randn(2, 1, 256, 256)

        features = encoder(depth)

        assert features.dim() == 4
        assert features.shape[1] == 64

    def test_backbone_with_fpn(self):
        """Test combined backbone with FPN."""
        model = create_backbone('base', fpn_channels=128, with_depth=True)
        x = torch.randn(2, 3, 256, 256)
        depth = torch.randn(2, 1, 256, 256)

        features = model(x, depth)

        assert len(features) == 4
        for feat in features.values():
            assert feat.shape[1] == 128


class TestOccupancyHead:
    """Tests for occupancy head components."""

    def test_view2dto3d(self):
        """Test 2D to 3D lifting."""
        v2v = View2DTo3D(
            in_channels=128,
            out_channels=64,
            voxel_size=(16, 64, 64)
        )
        features = torch.randn(2, 128, 32, 32)

        voxels = v2v(features)

        assert voxels.shape == (2, 64, 16, 64, 64)

    def test_coarse_occupancy_head(self):
        """Test coarse occupancy prediction."""
        head = CoarseOccupancyHead(
            in_channels=64,
            hidden_channels=64,
            num_classes=17
        )
        voxels = torch.randn(2, 64, 16, 64, 64)

        outputs = head(voxels)

        assert 'occupancy' in outputs
        assert 'semantic' in outputs
        assert 'uncertainty' in outputs
        assert outputs['occupancy'].shape == (2, 1, 16, 64, 64)
        assert outputs['semantic'].shape == (2, 17, 16, 64, 64)

    def test_fine_occupancy_head(self):
        """Test fine occupancy refinement."""
        head = FineOccupancyHead(
            in_channels=64,
            coarse_channels=64,
            hidden_channels=64,
            num_classes=17,
            upsample_factor=2
        )

        voxels = torch.randn(2, 64, 16, 64, 64)
        coarse_feats = torch.randn(2, 64, 16, 64, 64)

        outputs = head(voxels, coarse_feats)

        assert 'occupancy' in outputs
        assert 'semantic' in outputs
        # Check upsampled
        assert outputs['occupancy'].shape[-1] == 128

    def test_complete_occupancy_head(self):
        """Test complete occupancy head with coarse-to-fine."""
        head = OccupancyHead(
            in_channels=128,
            hidden_channels=64,
            num_classes=17,
            refine_boundaries=True
        )

        features = torch.randn(2, 128, 32, 32)

        # Test fast mode
        outputs_fast = head(features, inference_mode='fast')
        assert 'coarse_occupancy' in outputs_fast
        assert 'occupancy' in outputs_fast

        # Test balanced mode
        outputs_balanced = head(features, inference_mode='balanced')
        assert 'occupancy' in outputs_balanced


class TestModel:
    """Tests for complete model."""

    def test_create_model_all_configs(self):
        """Test model creation for all configurations."""
        configs = list_configs()

        for config_name in configs.keys():
            model = create_model(config_name, num_classes=17)
            assert model is not None

            x = torch.randn(1, 3, 128, 128)
            outputs = model(x)

            assert 'occupancy' in outputs
            assert 'semantic' in outputs

    def test_model_inference_modes(self):
        """Test different inference modes."""
        model = create_model('base', num_classes=17)
        model.eval()

        x = torch.randn(1, 3, 256, 256)

        for mode in ['fast', 'balanced', 'accurate']:
            model.set_inference_mode(mode)
            with torch.no_grad():
                outputs = model(x)
            assert 'occupancy' in outputs

    def test_model_parameter_count(self):
        """Test parameter counts are in expected ranges."""
        expected_ranges = {
            'nano': (0.5e6, 2e6),
            'tiny': (2e6, 5e6),
            'base': (5e6, 12e6),
            'large': (10e6, 25e6)
        }

        for config, (min_params, max_params) in expected_ranges.items():
            model = create_model(config, num_classes=17)
            params = sum(p.numel() for p in model.parameters())
            assert min_params <= params <= max_params, \
                f"{config}: {params} not in [{min_params}, {max_params}]"

    def test_model_save_load(self, tmp_path):
        """Test model saving and loading."""
        model = create_model('nano', num_classes=17)

        # Save
        save_path = tmp_path / "model.pt"
        model.save(save_path)

        # Load
        loaded = LightweightOccupancyNetwork.load(save_path)

        # Compare outputs
        x = torch.randn(1, 3, 128, 128)
        model.eval()
        loaded.eval()

        with torch.no_grad():
            out1 = model(x)
            out2 = loaded(x)

        torch.testing.assert_close(out1['occupancy'], out2['occupancy'])

    def test_model_with_depth(self):
        """Test model with depth input."""
        model = create_model('tiny', num_classes=17, with_depth=True)

        x = torch.randn(1, 3, 256, 256)
        depth = torch.randn(1, 1, 256, 256)

        outputs = model(x, depth=depth)

        assert 'occupancy' in outputs
        assert 'semantic' in outputs


class TestLosses:
    """Tests for loss functions."""

    def test_focal_loss(self):
        """Test focal loss computation."""
        loss_fn = FocalLoss(alpha=0.25, gamma=2.0)

        pred = torch.randn(2, 1, 16, 64, 64)
        target = torch.randint(0, 2, (2, 16, 64, 64)).float()

        loss = loss_fn(pred, target)

        assert loss.dim() == 0
        assert loss >= 0

    def test_semantic_focal_loss(self):
        """Test multi-class focal loss."""
        loss_fn = SemanticFocalLoss(num_classes=17)

        pred = torch.randn(2, 17, 16, 64, 64)
        target = torch.randint(0, 17, (2, 16, 64, 64))

        loss = loss_fn(pred, target)

        assert loss.dim() == 0
        assert loss >= 0

    def test_dice_loss(self):
        """Test Dice loss."""
        loss_fn = DiceLoss()

        pred = torch.randn(2, 1, 16, 64, 64)
        target = torch.randint(0, 2, (2, 16, 64, 64)).float()

        loss = loss_fn(pred, target)

        assert loss.dim() == 0
        assert 0 <= loss <= 1

    def test_hierarchical_loss(self):
        """Test hierarchical loss computation."""
        loss_fn = HierarchicalOccupancyLoss(num_classes=17)

        predictions = {
            'coarse_occupancy': torch.randn(2, 1, 8, 32, 32),
            'coarse_semantic': torch.randn(2, 17, 8, 32, 32),
            'occupancy': torch.randn(2, 1, 16, 64, 64),
            'semantic': torch.randn(2, 17, 16, 64, 64)
        }

        targets = {
            'occupancy': torch.randint(0, 2, (2, 16, 64, 64)).float(),
            'semantic': torch.randint(0, 17, (2, 16, 64, 64))
        }

        losses = loss_fn(predictions, targets)

        assert 'total_loss' in losses
        assert losses['total_loss'] >= 0


class TestDistillation:
    """Tests for knowledge distillation."""

    def test_distillation_loss(self):
        """Test distillation loss computation."""
        loss_fn = OccupancyDistillationLoss(temperature=4.0, alpha=0.7)

        student = torch.randn(2, 17, 16, 64, 64)
        teacher = torch.randn(2, 17, 16, 64, 64)
        targets = torch.randint(0, 17, (2, 16, 64, 64))

        loss = loss_fn(student, teacher, targets)

        assert loss.dim() == 0
        assert loss >= 0

    def test_attention_transfer(self):
        """Test attention transfer loss."""
        transfer = AttentionTransfer(p=2.0)

        student_feat = torch.randn(2, 64, 32, 32)
        teacher_feat = torch.randn(2, 128, 32, 32)

        loss = transfer(student_feat, teacher_feat)

        assert loss.dim() == 0
        assert loss >= 0


class TestGradients:
    """Tests for gradient flow."""

    def test_model_gradients(self):
        """Test gradients flow through model."""
        model = create_model('nano', num_classes=17)
        model.train()

        x = torch.randn(1, 3, 128, 128, requires_grad=True)
        outputs = model(x)

        loss = outputs['occupancy'].mean() + outputs['semantic'].mean()
        loss.backward()

        assert x.grad is not None
        assert x.grad.abs().sum() > 0

        # Check all parameters have gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
