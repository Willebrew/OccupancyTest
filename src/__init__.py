"""
Lightweight Occupancy Network

A production-ready, lightweight 3D occupancy network for autonomous driving
and robotics applications. Supports monocular and multi-camera inputs with
real-time inference on edge devices.
"""

from .backbone import LightweightBackbone, LightweightFPN, DepthEncoder
from .occupancy_head import OccupancyHead, View2DTo3D, CoarseOccupancyHead, FineOccupancyHead
from .model import LightweightOccupancyNetwork, create_model
from .losses import FocalLoss, SemanticFocalLoss, DepthConsistencyLoss, HierarchicalOccupancyLoss
from .distillation import OccupancyDistillationLoss, DistillationTrainer, AttentionTransfer

__version__ = "1.0.0"
__author__ = "Occupancy Network Team"

__all__ = [
    # Backbone
    "LightweightBackbone",
    "LightweightFPN",
    "DepthEncoder",
    # Occupancy Head
    "OccupancyHead",
    "View2DTo3D",
    "CoarseOccupancyHead",
    "FineOccupancyHead",
    # Model
    "LightweightOccupancyNetwork",
    "create_model",
    # Losses
    "FocalLoss",
    "SemanticFocalLoss",
    "DepthConsistencyLoss",
    "HierarchicalOccupancyLoss",
    # Distillation
    "OccupancyDistillationLoss",
    "DistillationTrainer",
    "AttentionTransfer",
]
