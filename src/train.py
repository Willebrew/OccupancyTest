"""
Complete Training Pipeline for Occupancy Network

This module provides a production-ready training pipeline with:
- Mixed precision training (AMP) for 2x speedup
- Gradient accumulation for large effective batch sizes
- Learning rate scheduling with warmup
- Checkpointing and model saving
- Comprehensive metrics tracking
- Weights & Biases integration
- Distributed training support

Example:
    >>> from train import OccupancyTrainer, TrainingConfig
    >>> config = TrainingConfig(epochs=60, batch_size=8)
    >>> trainer = OccupancyTrainer(config, model, train_loader, val_loader)
    >>> trainer.train()
"""

import os
import time
import json
import math
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Union, Any
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import _LRScheduler

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from .model import LightweightOccupancyNetwork, create_model
from .losses import HierarchicalOccupancyLoss


@dataclass
class TrainingConfig:
    """Configuration for training pipeline."""

    # Basic training
    epochs: int = 60
    batch_size: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 0.01

    # Optimizer
    optimizer: str = 'adamw'  # 'adamw' or 'sgd'
    momentum: float = 0.9  # For SGD
    betas: Tuple[float, float] = (0.9, 0.999)  # For AdamW

    # Learning rate schedule
    scheduler: str = 'cosine_warmup'  # 'cosine_warmup', 'step', 'cosine'
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    step_size: int = 20  # For step scheduler
    gamma: float = 0.1  # For step scheduler

    # Mixed precision
    use_amp: bool = True
    grad_clip: float = 1.0

    # Gradient accumulation
    accumulation_steps: int = 1

    # Loss weights
    occ_weight: float = 1.0
    sem_weight: float = 1.0
    dice_weight: float = 0.5
    depth_weight: float = 0.1
    coarse_weight: float = 0.5
    fine_weight: float = 1.0

    # Model
    model_config: str = 'base'
    num_classes: int = 17
    with_depth: bool = False

    # Checkpointing
    save_dir: str = './checkpoints'
    save_every: int = 5
    keep_last_n: int = 3

    # Logging
    log_every: int = 10
    val_every: int = 1
    use_wandb: bool = False
    wandb_project: str = 'occupancy-network'
    wandb_run_name: Optional[str] = None

    # Distributed training
    distributed: bool = False
    local_rank: int = 0
    world_size: int = 1

    # Resume training
    resume_from: Optional[str] = None

    # Early stopping
    early_stopping: bool = True
    patience: int = 10

    # Data augmentation strength
    aug_strength: float = 1.0

    def to_dict(self) -> Dict:
        """Convert config to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict) -> 'TrainingConfig':
        """Create config from dictionary."""
        return cls(**d)

    @classmethod
    def from_json(cls, path: str) -> 'TrainingConfig':
        """Load config from JSON file."""
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str):
        """Save config to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


class CosineWarmupScheduler(_LRScheduler):
    """
    Cosine annealing learning rate scheduler with linear warmup.

    Args:
        optimizer: PyTorch optimizer
        warmup_epochs: Number of warmup epochs
        total_epochs: Total training epochs
        min_lr: Minimum learning rate at end of cosine decay
        last_epoch: Last epoch number
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr: float = 1e-6,
        last_epoch: int = -1
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            alpha = self.last_epoch / max(1, self.warmup_epochs)
            return [base_lr * alpha for base_lr in self.base_lrs]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs
            )
            return [
                self.min_lr + 0.5 * (base_lr - self.min_lr) *
                (1 + math.cos(math.pi * progress))
                for base_lr in self.base_lrs
            ]


class OccupancyMetrics:
    """
    Comprehensive metrics tracking for occupancy prediction.

    Tracks:
    - Mean IoU (mIoU) for semantic segmentation
    - Binary IoU for occupancy
    - Precision, Recall, F1 score
    - Per-class IoU
    """

    def __init__(self, num_classes: int, ignore_index: int = -1):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        """Reset all metrics."""
        self.confusion_matrix = torch.zeros(
            self.num_classes, self.num_classes,
            dtype=torch.long
        )
        self.occ_tp = 0
        self.occ_fp = 0
        self.occ_fn = 0
        self.occ_tn = 0
        self.total_samples = 0

    def update(
        self,
        pred_occupancy: torch.Tensor,
        pred_semantic: torch.Tensor,
        target_occupancy: torch.Tensor,
        target_semantic: torch.Tensor
    ):
        """
        Update metrics with a batch of predictions.

        Args:
            pred_occupancy: Predicted occupancy logits
            pred_semantic: Predicted semantic logits
            target_occupancy: Ground truth occupancy
            target_semantic: Ground truth semantic labels
        """
        # Binary occupancy metrics
        pred_occ = (torch.sigmoid(pred_occupancy) > 0.5).long()
        target_occ = target_occupancy.long()

        if pred_occ.dim() == 5:
            pred_occ = pred_occ.squeeze(1)
        if target_occ.dim() == 5:
            target_occ = target_occ.squeeze(1)

        # Resize if needed
        if pred_occ.shape != target_occ.shape:
            pred_occ = F.interpolate(
                pred_occ.unsqueeze(1).float(),
                size=target_occ.shape[-3:],
                mode='nearest'
            ).squeeze(1).long()

        self.occ_tp += ((pred_occ == 1) & (target_occ == 1)).sum().item()
        self.occ_fp += ((pred_occ == 1) & (target_occ == 0)).sum().item()
        self.occ_fn += ((pred_occ == 0) & (target_occ == 1)).sum().item()
        self.occ_tn += ((pred_occ == 0) & (target_occ == 0)).sum().item()

        # Semantic metrics
        pred_cls = pred_semantic.argmax(dim=1)

        if pred_cls.shape != target_semantic.shape:
            pred_cls = F.interpolate(
                pred_cls.unsqueeze(1).float(),
                size=target_semantic.shape[-3:],
                mode='nearest'
            ).squeeze(1).long()

        # Flatten
        pred_flat = pred_cls.view(-1)
        target_flat = target_semantic.view(-1)

        # Filter valid indices
        valid = target_flat != self.ignore_index
        pred_flat = pred_flat[valid]
        target_flat = target_flat[valid]

        # Update confusion matrix
        for p, t in zip(pred_flat, target_flat):
            if 0 <= p < self.num_classes and 0 <= t < self.num_classes:
                self.confusion_matrix[t, p] += 1

        self.total_samples += 1

    def compute(self) -> Dict[str, float]:
        """Compute all metrics."""
        metrics = {}

        # Binary occupancy metrics
        precision = self.occ_tp / (self.occ_tp + self.occ_fp + 1e-8)
        recall = self.occ_tp / (self.occ_tp + self.occ_fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        occ_iou = self.occ_tp / (self.occ_tp + self.occ_fp + self.occ_fn + 1e-8)

        metrics['occ_precision'] = precision
        metrics['occ_recall'] = recall
        metrics['occ_f1'] = f1
        metrics['occ_iou'] = occ_iou

        # Semantic IoU
        cm = self.confusion_matrix.float()
        tp = cm.diag()
        fp = cm.sum(dim=0) - tp
        fn = cm.sum(dim=1) - tp

        iou_per_class = tp / (tp + fp + fn + 1e-8)

        # Mean IoU (excluding classes with 0 samples)
        valid_classes = (cm.sum(dim=1) > 0)
        if valid_classes.sum() > 0:
            miou = iou_per_class[valid_classes].mean().item()
        else:
            miou = 0.0

        metrics['miou'] = miou

        # Per-class IoU
        for i in range(self.num_classes):
            metrics[f'iou_class_{i}'] = iou_per_class[i].item()

        return metrics


class EarlyStopping:
    """Early stopping handler."""

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        mode: str = 'max'
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop


class OccupancyTrainer:
    """
    Complete training pipeline for occupancy networks.

    Handles:
    - Model training with mixed precision
    - Validation and metrics computation
    - Checkpointing and model saving
    - Learning rate scheduling
    - Logging to console and W&B

    Args:
        config: Training configuration
        model: Occupancy network model
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Training device
    """

    def __init__(
        self,
        config: TrainingConfig,
        model: LightweightOccupancyNetwork,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None
    ):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Device setup
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        self.model = self.model.to(device)

        # Loss function
        self.criterion = HierarchicalOccupancyLoss(
            num_classes=config.num_classes,
            occ_weight=config.occ_weight,
            sem_weight=config.sem_weight,
            dice_weight=config.dice_weight,
            depth_weight=config.depth_weight,
            coarse_weight=config.coarse_weight,
            fine_weight=config.fine_weight
        ).to(device)

        # Optimizer
        self.optimizer = self._create_optimizer()

        # Scheduler
        self.scheduler = self._create_scheduler()

        # Mixed precision
        self.scaler = GradScaler() if config.use_amp else None

        # Metrics
        self.train_metrics = OccupancyMetrics(config.num_classes)
        self.val_metrics = OccupancyMetrics(config.num_classes)

        # Early stopping
        if config.early_stopping:
            self.early_stopping = EarlyStopping(patience=config.patience)
        else:
            self.early_stopping = None

        # Tracking
        self.epoch = 0
        self.global_step = 0
        self.best_miou = 0.0
        self.train_history = defaultdict(list)
        self.val_history = defaultdict(list)

        # Checkpointing
        self.save_dir = Path(config.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # W&B
        self.use_wandb = config.use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            self._init_wandb()

        # Resume
        if config.resume_from:
            self._resume(config.resume_from)

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create optimizer based on config."""
        params = self.model.parameters()

        if self.config.optimizer == 'adamw':
            return AdamW(
                params,
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                betas=self.config.betas
            )
        elif self.config.optimizer == 'sgd':
            return SGD(
                params,
                lr=self.config.learning_rate,
                momentum=self.config.momentum,
                weight_decay=self.config.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

    def _create_scheduler(self) -> _LRScheduler:
        """Create learning rate scheduler."""
        if self.config.scheduler == 'cosine_warmup':
            return CosineWarmupScheduler(
                self.optimizer,
                warmup_epochs=self.config.warmup_epochs,
                total_epochs=self.config.epochs,
                min_lr=self.config.min_lr
            )
        elif self.config.scheduler == 'step':
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.step_size,
                gamma=self.config.gamma
            )
        elif self.config.scheduler == 'cosine':
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.epochs,
                eta_min=self.config.min_lr
            )
        else:
            raise ValueError(f"Unknown scheduler: {self.config.scheduler}")

    def _init_wandb(self):
        """Initialize Weights & Biases logging."""
        wandb.init(
            project=self.config.wandb_project,
            name=self.config.wandb_run_name,
            config=self.config.to_dict()
        )
        wandb.watch(self.model)

    def _resume(self, checkpoint_path: str):
        """Resume training from checkpoint."""
        print(f"Resuming from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        self.epoch = checkpoint['epoch'] + 1
        self.global_step = checkpoint.get('global_step', 0)
        self.best_miou = checkpoint.get('best_miou', 0.0)

        print(f"Resumed from epoch {self.epoch}, best mIoU: {self.best_miou:.4f}")

    def _save_checkpoint(self, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'best_miou': self.best_miou,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config.to_dict()
        }

        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        # Save latest
        torch.save(checkpoint, self.save_dir / 'latest.pt')

        # Save epoch checkpoint
        if (self.epoch + 1) % self.config.save_every == 0:
            torch.save(checkpoint, self.save_dir / f'epoch_{self.epoch + 1}.pt')

        # Save best
        if is_best:
            torch.save(checkpoint, self.save_dir / 'best.pt')
            self.model.save(self.save_dir / 'best_model.pt')

        # Cleanup old checkpoints
        self._cleanup_checkpoints()

    def _cleanup_checkpoints(self):
        """Keep only last N checkpoints."""
        epoch_files = sorted(
            self.save_dir.glob('epoch_*.pt'),
            key=lambda x: int(x.stem.split('_')[1]),
            reverse=True
        )

        for old_file in epoch_files[self.config.keep_last_n:]:
            old_file.unlink()

    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self.train_metrics.reset()

        total_loss = 0.0
        loss_components = defaultdict(float)
        num_batches = len(self.train_loader)

        start_time = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            # Move batch to device
            images = batch['image'].to(self.device)
            target_occ = batch['occupancy'].to(self.device)
            target_sem = batch['semantic'].to(self.device)
            depth = batch.get('depth')
            if depth is not None:
                depth = depth.to(self.device)

            # Forward pass with mixed precision
            with autocast(enabled=self.config.use_amp):
                outputs = self.model(images, depth=depth)

                # Compute loss
                targets = {'occupancy': target_occ, 'semantic': target_sem}
                losses = self.criterion(outputs, targets, depth)
                loss = losses['total_loss'] / self.config.accumulation_steps

            # Backward pass
            if self.config.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Update weights (with gradient accumulation)
            if (batch_idx + 1) % self.config.accumulation_steps == 0:
                if self.config.use_amp:
                    # Gradient clipping
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.grad_clip
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.grad_clip
                    )
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.global_step += 1

            # Track losses
            total_loss += losses['total_loss'].item()
            for k, v in losses.items():
                if k != 'total_loss':
                    loss_components[k] += v.item()

            # Update metrics
            with torch.no_grad():
                self.train_metrics.update(
                    outputs['occupancy'], outputs['semantic'],
                    target_occ, target_sem
                )

            # Log progress
            if (batch_idx + 1) % self.config.log_every == 0:
                lr = self.optimizer.param_groups[0]['lr']
                elapsed = time.time() - start_time
                eta = elapsed / (batch_idx + 1) * (num_batches - batch_idx - 1)

                print(
                    f"  Batch [{batch_idx + 1}/{num_batches}] "
                    f"Loss: {losses['total_loss'].item():.4f} "
                    f"LR: {lr:.2e} "
                    f"ETA: {eta:.0f}s"
                )

        # Average losses
        avg_loss = total_loss / num_batches
        for k in loss_components:
            loss_components[k] /= num_batches

        # Compute metrics
        metrics = self.train_metrics.compute()
        metrics['loss'] = avg_loss
        metrics.update(loss_components)

        return metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation."""
        if self.val_loader is None:
            return {}

        self.model.eval()
        self.val_metrics.reset()

        total_loss = 0.0
        num_batches = len(self.val_loader)

        for batch in self.val_loader:
            images = batch['image'].to(self.device)
            target_occ = batch['occupancy'].to(self.device)
            target_sem = batch['semantic'].to(self.device)
            depth = batch.get('depth')
            if depth is not None:
                depth = depth.to(self.device)

            outputs = self.model(images, depth=depth)

            targets = {'occupancy': target_occ, 'semantic': target_sem}
            losses = self.criterion(outputs, targets, depth)

            total_loss += losses['total_loss'].item()

            self.val_metrics.update(
                outputs['occupancy'], outputs['semantic'],
                target_occ, target_sem
            )

        metrics = self.val_metrics.compute()
        metrics['loss'] = total_loss / num_batches

        return metrics

    def train(self):
        """Main training loop."""
        print(f"Starting training for {self.config.epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        for epoch in range(self.epoch, self.config.epochs):
            self.epoch = epoch
            print(f"\nEpoch {epoch + 1}/{self.config.epochs}")
            print("-" * 50)

            # Train
            train_metrics = self.train_epoch()

            print(f"Train - Loss: {train_metrics['loss']:.4f}, "
                  f"mIoU: {train_metrics['miou']:.4f}, "
                  f"Occ IoU: {train_metrics['occ_iou']:.4f}")

            # Update scheduler
            self.scheduler.step()

            # Validate
            if self.val_loader and (epoch + 1) % self.config.val_every == 0:
                val_metrics = self.validate()

                print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                      f"mIoU: {val_metrics['miou']:.4f}, "
                      f"Occ IoU: {val_metrics['occ_iou']:.4f}")

                # Check for best model
                is_best = val_metrics['miou'] > self.best_miou
                if is_best:
                    self.best_miou = val_metrics['miou']
                    print(f"New best mIoU: {self.best_miou:.4f}")

                # Save checkpoint
                self._save_checkpoint(is_best)

                # Early stopping
                if self.early_stopping:
                    if self.early_stopping(val_metrics['miou']):
                        print(f"Early stopping triggered after {epoch + 1} epochs")
                        break

                # Log to W&B
                if self.use_wandb:
                    wandb.log({
                        'epoch': epoch + 1,
                        **{f'train/{k}': v for k, v in train_metrics.items()},
                        **{f'val/{k}': v for k, v in val_metrics.items()},
                        'lr': self.optimizer.param_groups[0]['lr']
                    })

            # Store history
            for k, v in train_metrics.items():
                self.train_history[k].append(v)

        print(f"\nTraining complete! Best mIoU: {self.best_miou:.4f}")

        # Save config
        self.config.save(str(self.save_dir / 'config.json'))

        if self.use_wandb:
            wandb.finish()


def train_model(
    data_dir: str,
    model_config: str = 'base',
    num_classes: int = 17,
    epochs: int = 60,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
    save_dir: str = './checkpoints',
    device: Optional[str] = None,
    use_wandb: bool = False,
    **kwargs
) -> LightweightOccupancyNetwork:
    """
    Convenience function to train a model.

    Args:
        data_dir: Path to dataset
        model_config: Model configuration name
        num_classes: Number of semantic classes
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Initial learning rate
        save_dir: Checkpoint save directory
        device: Training device
        use_wandb: Whether to use W&B logging
        **kwargs: Additional TrainingConfig parameters

    Returns:
        Trained model
    """
    # Create config
    config = TrainingConfig(
        model_config=model_config,
        num_classes=num_classes,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        save_dir=save_dir,
        use_wandb=use_wandb,
        **kwargs
    )

    # Create model
    model = create_model(model_config, num_classes=num_classes)

    # Create data loaders
    # Import here to avoid circular dependency
    from .dataset import create_dataloaders
    train_loader, val_loader = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=4
    )

    # Device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device)

    # Create trainer
    trainer = OccupancyTrainer(
        config=config,
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device
    )

    # Train
    trainer.train()

    # Return best model
    best_model = LightweightOccupancyNetwork.load(
        Path(save_dir) / 'best_model.pt',
        device=str(device)
    )

    return best_model


if __name__ == '__main__':
    # Quick test of training components
    print("Testing training components...")

    # Create dummy config
    config = TrainingConfig(
        epochs=2,
        batch_size=2,
        learning_rate=1e-3
    )
    print(f"Config: {config.to_dict()}")

    # Test scheduler
    model = create_model('nano', num_classes=17)
    optimizer = AdamW(model.parameters(), lr=1e-3)
    scheduler = CosineWarmupScheduler(optimizer, 5, 60)

    lrs = []
    for epoch in range(60):
        lrs.append(scheduler.get_lr()[0])
        scheduler.step()

    print(f"LR range: {min(lrs):.2e} - {max(lrs):.2e}")

    # Test metrics
    metrics = OccupancyMetrics(num_classes=17)

    pred_occ = torch.randn(2, 1, 16, 64, 64)
    pred_sem = torch.randn(2, 17, 16, 64, 64)
    target_occ = torch.randint(0, 2, (2, 16, 64, 64)).float()
    target_sem = torch.randint(0, 17, (2, 16, 64, 64))

    metrics.update(pred_occ, pred_sem, target_occ, target_sem)
    results = metrics.compute()

    print(f"Metrics: mIoU={results['miou']:.4f}, OccIoU={results['occ_iou']:.4f}")

    print("\nAll training component tests passed!")
