"""
Loss Functions for Occupancy Network Training

This module implements specialized loss functions for training occupancy
networks, handling the unique challenges of 3D occupancy prediction:

- Severe class imbalance (90%+ empty voxels)
- Multi-class semantic segmentation
- Hierarchical coarse-to-fine supervision
- Optional depth consistency constraints

Key Components:
- FocalLoss: Addresses class imbalance for binary occupancy
- SemanticFocalLoss: Multi-class focal loss for semantics
- DepthConsistencyLoss: Enforces geometric consistency with depth
- HierarchicalOccupancyLoss: Combined loss for coarse-to-fine training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List
import math


class FocalLoss(nn.Module):
    """
    Focal Loss for binary classification with class imbalance.

    Addresses the severe class imbalance in occupancy prediction where
    ~90% of voxels are empty. Focal loss down-weights easy examples
    and focuses on hard negatives.

    Loss = -alpha * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: Weighting factor for positive class (default: 0.25)
        gamma: Focusing parameter (default: 2.0)
        reduction: 'none', 'mean', or 'sum'

    Reference:
        Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            inputs: Predicted logits (B, 1, D, H, W) or (B, D, H, W)
            targets: Ground truth binary labels (B, 1, D, H, W) or (B, D, H, W)
            mask: Optional valid region mask

        Returns:
            Focal loss value
        """
        # Handle different input shapes
        if inputs.dim() == 5 and inputs.size(1) == 1:
            inputs = inputs.squeeze(1)
        if targets.dim() == 5 and targets.size(1) == 1:
            targets = targets.squeeze(1)

        # Ensure targets are float
        targets = targets.float()

        # Compute probabilities
        p = torch.sigmoid(inputs)

        # Binary cross entropy
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )

        # Compute p_t
        p_t = p * targets + (1 - p) * (1 - targets)

        # Compute focal weight
        focal_weight = (1 - p_t) ** self.gamma

        # Compute alpha weight
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # Final focal loss
        focal_loss = alpha_t * focal_weight * bce_loss

        # Apply mask if provided
        if mask is not None:
            if mask.dim() == 5 and mask.size(1) == 1:
                mask = mask.squeeze(1)
            focal_loss = focal_loss * mask.float()

            if self.reduction == 'mean':
                return focal_loss.sum() / (mask.sum() + 1e-8)
            elif self.reduction == 'sum':
                return focal_loss.sum()
            else:
                return focal_loss

        # Reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class SemanticFocalLoss(nn.Module):
    """
    Multi-class Focal Loss for semantic segmentation.

    Extension of focal loss to multi-class classification,
    with per-class weighting support.

    Args:
        num_classes: Number of semantic classes
        alpha: Per-class weights or single weight (default: None)
        gamma: Focusing parameter (default: 2.0)
        ignore_index: Label index to ignore (default: -1)
        reduction: 'none', 'mean', or 'sum'
    """

    def __init__(
        self,
        num_classes: int,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        ignore_index: int = -1,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

        # Class weights
        if alpha is None:
            self.register_buffer('alpha', torch.ones(num_classes))
        else:
            self.register_buffer('alpha', alpha)

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute multi-class focal loss.

        Args:
            inputs: Predicted logits (B, C, D, H, W)
            targets: Ground truth class indices (B, D, H, W) as long tensor
            mask: Optional valid region mask

        Returns:
            Multi-class focal loss value
        """
        B, C, *spatial = inputs.shape
        targets = targets.long()

        # Create valid mask (not ignore_index)
        valid_mask = targets != self.ignore_index
        if mask is not None:
            valid_mask = valid_mask & mask.bool()

        # Replace ignore_index with 0 for gather (will be masked out)
        targets_safe = targets.clone()
        targets_safe[~valid_mask] = 0

        # Softmax probabilities
        p = F.softmax(inputs, dim=1)

        # Gather probabilities for true classes
        # targets_safe: (B, D, H, W) -> (B, 1, D, H, W)
        targets_one_hot = targets_safe.unsqueeze(1)
        p_t = p.gather(1, targets_one_hot).squeeze(1)  # (B, D, H, W)

        # Cross entropy loss
        ce_loss = F.cross_entropy(
            inputs, targets_safe,
            reduction='none',
            ignore_index=-100  # We handle masking ourselves
        )

        # Focal weight
        focal_weight = (1 - p_t) ** self.gamma

        # Alpha weight per class
        alpha_weight = self.alpha[targets_safe]

        # Combine
        focal_loss = alpha_weight * focal_weight * ce_loss

        # Apply mask
        focal_loss = focal_loss * valid_mask.float()

        if self.reduction == 'mean':
            return focal_loss.sum() / (valid_mask.sum() + 1e-8)
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.

    Measures overlap between prediction and ground truth,
    naturally handles class imbalance.

    Args:
        smooth: Smoothing factor to avoid division by zero
        reduction: 'none', 'mean', or 'sum'
    """

    def __init__(self, smooth: float = 1.0, reduction: str = 'mean'):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute Dice loss.

        Args:
            inputs: Predicted logits
            targets: Ground truth binary labels
            mask: Optional valid region mask

        Returns:
            Dice loss value
        """
        # Flatten spatial dimensions
        if inputs.dim() == 5 and inputs.size(1) == 1:
            inputs = inputs.squeeze(1)
        if targets.dim() == 5 and targets.size(1) == 1:
            targets = targets.squeeze(1)

        probs = torch.sigmoid(inputs)
        targets = targets.float()

        if mask is not None:
            if mask.dim() == 5 and mask.size(1) == 1:
                mask = mask.squeeze(1)
            probs = probs * mask.float()
            targets = targets * mask.float()

        # Flatten
        probs_flat = probs.view(probs.size(0), -1)
        targets_flat = targets.view(targets.size(0), -1)

        # Dice coefficient
        intersection = (probs_flat * targets_flat).sum(dim=1)
        union = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice

        if self.reduction == 'mean':
            return dice_loss.mean()
        elif self.reduction == 'sum':
            return dice_loss.sum()
        else:
            return dice_loss


class LovaszSoftmaxLoss(nn.Module):
    """
    Lovasz-Softmax Loss for semantic segmentation.

    Directly optimizes the IoU metric, particularly effective
    for imbalanced segmentation problems.

    Args:
        classes: 'all' for all classes, 'present' for classes in batch
        ignore_index: Label index to ignore
        per_image: Compute loss per image then average
    """

    def __init__(
        self,
        classes: str = 'present',
        ignore_index: int = -1,
        per_image: bool = False
    ):
        super().__init__()
        self.classes = classes
        self.ignore_index = ignore_index
        self.per_image = per_image

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Lovasz-Softmax loss.

        Args:
            inputs: Predicted logits (B, C, D, H, W)
            targets: Ground truth class indices (B, D, H, W)

        Returns:
            Lovasz-Softmax loss value
        """
        probs = F.softmax(inputs, dim=1)
        num_classes = inputs.size(1)

        if self.per_image:
            losses = []
            for prob, target in zip(probs, targets):
                losses.append(
                    self._lovasz_softmax_flat(
                        prob.unsqueeze(0),
                        target.unsqueeze(0),
                        num_classes
                    )
                )
            return torch.stack(losses).mean()
        else:
            return self._lovasz_softmax_flat(probs, targets, num_classes)

    def _lovasz_softmax_flat(
        self,
        probs: torch.Tensor,
        targets: torch.Tensor,
        num_classes: int
    ) -> torch.Tensor:
        """Compute Lovasz-Softmax loss on flattened tensors."""
        # Flatten
        B, C, *spatial = probs.shape
        probs = probs.permute(0, *range(2, 2 + len(spatial)), 1).contiguous()
        probs = probs.view(-1, C)
        targets = targets.view(-1)

        # Filter ignore index
        valid = targets != self.ignore_index
        probs = probs[valid]
        targets = targets[valid]

        if probs.numel() == 0:
            return probs.sum() * 0.0

        # Compute per-class losses
        losses = []
        classes = range(num_classes) if self.classes == 'all' else targets.unique()

        for c in classes:
            fg = (targets == c).float()
            if fg.sum() == 0 and self.classes == 'present':
                continue

            errors = (fg - probs[:, c]).abs()
            errors_sorted, perm = torch.sort(errors, descending=True)
            fg_sorted = fg[perm]

            # Lovasz extension
            grad = self._lovasz_grad(fg_sorted)
            loss = (errors_sorted * grad).sum()
            losses.append(loss)

        if len(losses) == 0:
            return probs.sum() * 0.0

        return torch.stack(losses).mean()

    @staticmethod
    def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
        """Compute gradient of Lovasz extension."""
        p = len(gt_sorted)
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.cumsum(0)
        union = gts + (1 - gt_sorted).cumsum(0)
        jaccard = 1 - intersection / union
        if p > 1:
            jaccard[1:] = jaccard[1:] - jaccard[:-1]
        return jaccard


class DepthConsistencyLoss(nn.Module):
    """
    Depth consistency loss for geometric supervision.

    Encourages the predicted occupancy to be consistent with
    the observed depth map (from sensor or mono-depth estimation).

    Args:
        min_depth: Minimum valid depth
        max_depth: Maximum valid depth
        num_bins: Number of depth bins for discretization
        temperature: Softmax temperature for depth distribution
    """

    def __init__(
        self,
        min_depth: float = 0.1,
        max_depth: float = 50.0,
        num_bins: int = 64,
        temperature: float = 1.0
    ):
        super().__init__()
        self.min_depth = min_depth
        self.max_depth = max_depth
        self.num_bins = num_bins
        self.temperature = temperature

        # Depth bin centers
        self.register_buffer(
            'depth_bins',
            torch.linspace(min_depth, max_depth, num_bins)
        )

    def forward(
        self,
        pred_occupancy: torch.Tensor,
        depth_map: torch.Tensor,
        camera_intrinsics: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute depth consistency loss.

        Args:
            pred_occupancy: Predicted occupancy (B, 1, D, H, W)
            depth_map: Ground truth depth (B, 1, H_img, W_img)
            camera_intrinsics: Camera matrix (B, 3, 3)

        Returns:
            Depth consistency loss value
        """
        B, _, D, H, W = pred_occupancy.shape

        # Squeeze channel dim
        occ = pred_occupancy.squeeze(1)  # (B, D, H, W)
        depth = depth_map.squeeze(1)  # (B, H_img, W_img)

        # Resize depth to match occupancy spatial dims
        depth_resized = F.interpolate(
            depth.unsqueeze(1),
            size=(H, W),
            mode='bilinear',
            align_corners=False
        ).squeeze(1)

        # Create valid mask (depth within range)
        valid_mask = (depth_resized >= self.min_depth) & (depth_resized <= self.max_depth)

        # Convert depth to bin indices
        depth_normalized = (depth_resized - self.min_depth) / (self.max_depth - self.min_depth)
        depth_bins = (depth_normalized * (D - 1)).clamp(0, D - 1)

        # Expected depth from occupancy
        # Sum of (bin_depth * occupancy_prob) along depth axis
        occ_prob = torch.sigmoid(occ)  # (B, D, H, W)

        # Depth values for each bin
        bin_depths = torch.linspace(
            self.min_depth, self.max_depth, D,
            device=occ.device
        ).view(1, D, 1, 1)

        # Expected depth
        pred_depth = (occ_prob * bin_depths).sum(dim=1)  # (B, H, W)

        # L1 loss on depth
        depth_error = torch.abs(pred_depth - depth_resized)
        depth_error = depth_error * valid_mask.float()

        loss = depth_error.sum() / (valid_mask.sum() + 1e-8)

        return loss


class BoundaryLoss(nn.Module):
    """
    Boundary-aware loss for improved edge prediction.

    Applies higher weight to voxels near class boundaries,
    encouraging sharper predictions at object edges.

    Args:
        kernel_size: Size of dilation kernel for boundary detection
        weight: Weight multiplier for boundary voxels
    """

    def __init__(self, kernel_size: int = 3, weight: float = 2.0):
        super().__init__()
        self.kernel_size = kernel_size
        self.weight = weight

        # 3D dilation kernel
        self.register_buffer(
            'kernel',
            torch.ones(1, 1, kernel_size, kernel_size, kernel_size)
        )

    def get_boundary_mask(self, targets: torch.Tensor) -> torch.Tensor:
        """Detect boundary voxels via morphological operations."""
        if targets.dim() == 4:
            targets = targets.unsqueeze(1)

        targets_float = targets.float()

        # Dilate
        dilated = F.conv3d(
            targets_float,
            self.kernel,
            padding=self.kernel_size // 2
        ) > 0

        # Erode
        eroded = F.conv3d(
            targets_float,
            self.kernel,
            padding=self.kernel_size // 2
        ) == self.kernel_size ** 3

        # Boundary = dilated XOR eroded
        boundary = (dilated.float() - eroded.float()).abs()

        return boundary

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        base_loss_fn: nn.Module
    ) -> torch.Tensor:
        """
        Compute boundary-weighted loss.

        Args:
            inputs: Predicted logits
            targets: Ground truth
            base_loss_fn: Base loss function to weight

        Returns:
            Boundary-weighted loss
        """
        # Get boundary mask
        boundary_mask = self.get_boundary_mask(targets)

        # Compute weights: higher at boundaries
        weights = 1.0 + (self.weight - 1.0) * boundary_mask

        # Get per-voxel loss
        with torch.no_grad():
            base_loss = base_loss_fn(inputs, targets)

        # Apply weights (if base_loss is unreduced)
        if base_loss.dim() > 0:
            weighted_loss = (base_loss * weights.squeeze(1)).mean()
        else:
            # Estimate boundary contribution
            boundary_ratio = boundary_mask.mean()
            weighted_loss = base_loss * (1 + (self.weight - 1) * boundary_ratio)

        return weighted_loss


class HierarchicalOccupancyLoss(nn.Module):
    """
    Complete hierarchical loss for coarse-to-fine occupancy training.

    Combines multiple loss components with configurable weights:
    - Binary occupancy loss (focal)
    - Semantic segmentation loss (focal)
    - Dice loss for shape
    - Depth consistency (optional)
    - Boundary enhancement (optional)

    Args:
        num_classes: Number of semantic classes
        occ_weight: Weight for binary occupancy loss
        sem_weight: Weight for semantic loss
        dice_weight: Weight for dice loss
        depth_weight: Weight for depth consistency
        boundary_weight: Weight for boundary loss
        coarse_weight: Weight for coarse-level supervision
        fine_weight: Weight for fine-level supervision
        focal_alpha: Focal loss alpha
        focal_gamma: Focal loss gamma
    """

    def __init__(
        self,
        num_classes: int = 17,
        occ_weight: float = 1.0,
        sem_weight: float = 1.0,
        dice_weight: float = 0.5,
        depth_weight: float = 0.1,
        boundary_weight: float = 0.0,
        coarse_weight: float = 0.5,
        fine_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None
    ):
        super().__init__()

        self.occ_weight = occ_weight
        self.sem_weight = sem_weight
        self.dice_weight = dice_weight
        self.depth_weight = depth_weight
        self.boundary_weight = boundary_weight
        self.coarse_weight = coarse_weight
        self.fine_weight = fine_weight

        # Loss functions
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.semantic_focal = SemanticFocalLoss(
            num_classes=num_classes,
            alpha=class_weights,
            gamma=focal_gamma
        )
        self.dice_loss = DiceLoss()

        if depth_weight > 0:
            self.depth_loss = DepthConsistencyLoss()
        else:
            self.depth_loss = None

        if boundary_weight > 0:
            self.boundary_loss = BoundaryLoss(weight=2.0)
        else:
            self.boundary_loss = None

    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        depth_map: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute hierarchical loss.

        Args:
            predictions: Model outputs containing:
                - 'coarse_occupancy': Coarse occupancy logits
                - 'coarse_semantic': Coarse semantic logits
                - 'occupancy': Final occupancy logits (or 'fine_occupancy')
                - 'semantic': Final semantic logits (or 'fine_semantic')
            targets: Ground truth containing:
                - 'occupancy': Binary occupancy labels
                - 'semantic': Semantic class labels
            depth_map: Optional depth ground truth

        Returns:
            Dictionary of loss components and total loss
        """
        losses = {}
        total_loss = 0.0

        # Get target occupancy and semantic at appropriate resolutions
        target_occ = targets['occupancy']
        target_sem = targets['semantic']

        # Coarse-level losses
        if 'coarse_occupancy' in predictions:
            coarse_occ = predictions['coarse_occupancy']
            coarse_sem = predictions['coarse_semantic']

            # Resize targets to coarse resolution
            coarse_size = coarse_occ.shape[-3:]
            target_occ_coarse = F.interpolate(
                target_occ.unsqueeze(1).float(),
                size=coarse_size,
                mode='nearest'
            ).squeeze(1)
            target_sem_coarse = F.interpolate(
                target_sem.unsqueeze(1).float(),
                size=coarse_size,
                mode='nearest'
            ).squeeze(1).long()

            # Coarse occupancy loss
            coarse_occ_loss = self.focal_loss(coarse_occ, target_occ_coarse)
            losses['coarse_occ_loss'] = coarse_occ_loss
            total_loss = total_loss + self.coarse_weight * self.occ_weight * coarse_occ_loss

            # Coarse semantic loss
            coarse_sem_loss = self.semantic_focal(coarse_sem, target_sem_coarse)
            losses['coarse_sem_loss'] = coarse_sem_loss
            total_loss = total_loss + self.coarse_weight * self.sem_weight * coarse_sem_loss

        # Fine-level losses
        fine_occ_key = 'fine_occupancy' if 'fine_occupancy' in predictions else 'occupancy'
        fine_sem_key = 'fine_semantic' if 'fine_semantic' in predictions else 'semantic'

        if fine_occ_key in predictions:
            fine_occ = predictions[fine_occ_key]
            fine_sem = predictions[fine_sem_key]

            # Resize targets to fine resolution
            fine_size = fine_occ.shape[-3:]
            target_occ_fine = F.interpolate(
                target_occ.unsqueeze(1).float(),
                size=fine_size,
                mode='nearest'
            ).squeeze(1)
            target_sem_fine = F.interpolate(
                target_sem.unsqueeze(1).float(),
                size=fine_size,
                mode='nearest'
            ).squeeze(1).long()

            # Fine occupancy loss
            fine_occ_loss = self.focal_loss(fine_occ, target_occ_fine)
            losses['fine_occ_loss'] = fine_occ_loss
            total_loss = total_loss + self.fine_weight * self.occ_weight * fine_occ_loss

            # Fine semantic loss
            fine_sem_loss = self.semantic_focal(fine_sem, target_sem_fine)
            losses['fine_sem_loss'] = fine_sem_loss
            total_loss = total_loss + self.fine_weight * self.sem_weight * fine_sem_loss

            # Dice loss on occupancy
            if self.dice_weight > 0:
                dice = self.dice_loss(fine_occ, target_occ_fine)
                losses['dice_loss'] = dice
                total_loss = total_loss + self.dice_weight * dice

            # Boundary loss
            if self.boundary_loss is not None and self.boundary_weight > 0:
                boundary = self.boundary_loss(
                    fine_occ, target_occ_fine,
                    self.focal_loss
                )
                losses['boundary_loss'] = boundary
                total_loss = total_loss + self.boundary_weight * boundary

        # Depth consistency loss
        if self.depth_loss is not None and depth_map is not None and self.depth_weight > 0:
            depth_consistency = self.depth_loss(
                predictions.get('occupancy', predictions.get('fine_occupancy')),
                depth_map
            )
            losses['depth_loss'] = depth_consistency
            total_loss = total_loss + self.depth_weight * depth_consistency

        losses['total_loss'] = total_loss

        return losses


def compute_class_weights(
    dataset_stats: Dict[str, float],
    num_classes: int,
    method: str = 'inverse_freq'
) -> torch.Tensor:
    """
    Compute class weights from dataset statistics.

    Args:
        dataset_stats: Dictionary with class frequencies
        num_classes: Number of classes
        method: 'inverse_freq' or 'effective_num'

    Returns:
        Tensor of class weights
    """
    freqs = torch.zeros(num_classes)
    for cls_id, freq in dataset_stats.items():
        if isinstance(cls_id, int) and cls_id < num_classes:
            freqs[cls_id] = freq

    if method == 'inverse_freq':
        # Inverse frequency weighting
        weights = 1.0 / (freqs + 1e-8)
        weights = weights / weights.sum() * num_classes

    elif method == 'effective_num':
        # Effective number of samples (Cui et al.)
        beta = 0.9999
        effective_num = 1.0 - torch.pow(beta, freqs)
        weights = (1.0 - beta) / (effective_num + 1e-8)
        weights = weights / weights.sum() * num_classes

    else:
        raise ValueError(f"Unknown method: {method}")

    return weights


if __name__ == '__main__':
    # Test loss functions
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Testing on device: {device}")

    B, C, D, H, W = 2, 17, 16, 64, 64

    # Test FocalLoss
    print("\nTesting FocalLoss...")
    focal = FocalLoss().to(device)
    pred_occ = torch.randn(B, 1, D, H, W).to(device)
    target_occ = torch.randint(0, 2, (B, D, H, W)).float().to(device)
    loss = focal(pred_occ, target_occ)
    print(f"  Focal loss: {loss.item():.4f}")

    # Test SemanticFocalLoss
    print("\nTesting SemanticFocalLoss...")
    sem_focal = SemanticFocalLoss(num_classes=C).to(device)
    pred_sem = torch.randn(B, C, D, H, W).to(device)
    target_sem = torch.randint(0, C, (B, D, H, W)).to(device)
    loss = sem_focal(pred_sem, target_sem)
    print(f"  Semantic focal loss: {loss.item():.4f}")

    # Test DiceLoss
    print("\nTesting DiceLoss...")
    dice = DiceLoss().to(device)
    loss = dice(pred_occ, target_occ)
    print(f"  Dice loss: {loss.item():.4f}")

    # Test HierarchicalOccupancyLoss
    print("\nTesting HierarchicalOccupancyLoss...")
    hier_loss = HierarchicalOccupancyLoss(
        num_classes=C,
        occ_weight=1.0,
        sem_weight=1.0,
        dice_weight=0.5,
        depth_weight=0.1,
        coarse_weight=0.5,
        fine_weight=1.0
    ).to(device)

    predictions = {
        'coarse_occupancy': torch.randn(B, 1, 8, 32, 32).to(device),
        'coarse_semantic': torch.randn(B, C, 8, 32, 32).to(device),
        'fine_occupancy': pred_occ,
        'fine_semantic': pred_sem,
        'occupancy': pred_occ,
        'semantic': pred_sem,
    }

    targets = {
        'occupancy': target_occ,
        'semantic': target_sem,
    }

    depth = torch.rand(B, 1, 256, 256).to(device) * 50  # 0-50m depth

    losses = hier_loss(predictions, targets, depth)

    print("  Loss components:")
    for name, value in losses.items():
        print(f"    {name}: {value.item():.4f}")

    print("\nAll tests passed!")
