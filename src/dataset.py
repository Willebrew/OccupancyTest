"""
Dataset Loaders for Occupancy Network Training

This module provides dataset implementations for popular 3D occupancy
benchmarks with data augmentation and preprocessing.

Supported Datasets:
- SemanticKITTI: Outdoor driving scenes with dense semantic labels
- nuScenes Occupancy: Multi-camera 3D occupancy benchmark
- Custom datasets: Easy-to-extend base class

Key Features:
- Efficient data loading with caching
- Comprehensive data augmentation
- Depth projection from point clouds
- Multi-camera support for nuScenes
"""

import os
import json
import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass
import random

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import cv2

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


# SemanticKITTI label mapping
SEMANTICKITTI_LABELS = {
    0: 'unlabeled',
    1: 'car',
    2: 'bicycle',
    3: 'motorcycle',
    4: 'truck',
    5: 'other-vehicle',
    6: 'person',
    7: 'bicyclist',
    8: 'motorcyclist',
    9: 'road',
    10: 'parking',
    11: 'sidewalk',
    12: 'other-ground',
    13: 'building',
    14: 'fence',
    15: 'vegetation',
    16: 'trunk',
    17: 'terrain',
    18: 'pole',
    19: 'traffic-sign'
}

# Mapping from full labels to training labels (0-16 + ignore)
SEMANTICKITTI_LEARNING_MAP = {
    0: 0,    # unlabeled -> 0 (ignore)
    1: 0,    # outlier -> 0 (ignore)
    10: 1,   # car
    11: 2,   # bicycle
    13: 5,   # bus
    15: 3,   # motorcycle
    16: 5,   # on-rails (treat as other-vehicle)
    18: 4,   # truck
    20: 5,   # other-vehicle
    30: 6,   # person
    31: 7,   # bicyclist
    32: 8,   # motorcyclist
    40: 9,   # road
    44: 10,  # parking
    48: 11,  # sidewalk
    49: 12,  # other-ground
    50: 13,  # building
    51: 14,  # fence
    52: 0,   # other-structure -> ignore
    60: 0,   # lane-marking -> ignore
    70: 15,  # vegetation
    71: 16,  # trunk
    72: 17,  # terrain
    80: 18,  # pole
    81: 19,  # traffic-sign
    99: 0,   # other-object -> ignore
    252: 1,  # moving-car -> car
    253: 5,  # moving-bus -> other-vehicle
    254: 6,  # moving-person -> person
    255: 7,  # moving-bicyclist -> bicyclist
    256: 8,  # moving-motorcyclist -> motorcyclist
    257: 5,  # moving-on-rails -> other-vehicle
    258: 4,  # moving-truck -> truck
    259: 5,  # moving-other-vehicle -> other-vehicle
}


@dataclass
class OccupancyAugmentation:
    """Data augmentation configuration for occupancy training."""

    # Geometric augmentations
    horizontal_flip: bool = True
    vertical_flip: bool = False
    random_rotation: float = 0.0  # Max rotation in degrees
    random_scale: Tuple[float, float] = (0.9, 1.1)

    # Photometric augmentations
    color_jitter: bool = True
    brightness: float = 0.2
    contrast: float = 0.2
    saturation: float = 0.2
    hue: float = 0.1

    # Spatial augmentations
    random_crop: bool = True
    crop_size: Tuple[int, int] = (256, 256)

    # 3D augmentations
    random_drop_voxels: float = 0.0  # Probability of dropping voxels
    voxel_noise: float = 0.0  # Noise std for voxel positions


class BaseOccupancyDataset(Dataset):
    """
    Base dataset class for 3D occupancy prediction.

    Provides common functionality for loading images, depth maps,
    and occupancy labels with augmentation.

    Args:
        data_dir: Path to dataset directory
        split: 'train', 'val', or 'test'
        transform: Optional image transforms
        augmentation: Augmentation configuration
        image_size: Target image size (H, W)
        voxel_size: Target voxel grid size (D, H, W)
    """

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        augmentation: Optional[OccupancyAugmentation] = None,
        image_size: Tuple[int, int] = (256, 256),
        voxel_size: Tuple[int, int, int] = (16, 64, 64)
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.augmentation = augmentation if split == 'train' else None
        self.image_size = image_size
        self.voxel_size = voxel_size

        # Will be populated by subclasses
        self.samples: List[Dict] = []

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        raise NotImplementedError("Subclasses must implement __getitem__")

    def load_image(self, path: str) -> np.ndarray:
        """Load and resize image."""
        if PIL_AVAILABLE:
            img = Image.open(path).convert('RGB')
            img = img.resize((self.image_size[1], self.image_size[0]), Image.BILINEAR)
            img = np.array(img)
        else:
            img = cv2.imread(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.image_size[1], self.image_size[0]))
        return img

    def load_depth(self, path: str) -> np.ndarray:
        """Load depth map (16-bit PNG)."""
        depth = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
        if depth is None:
            depth = np.zeros(self.image_size, dtype=np.float32)
        else:
            depth = depth.astype(np.float32) / 256.0  # Convert to meters
            depth = cv2.resize(depth, (self.image_size[1], self.image_size[0]))
        return depth

    def apply_augmentation(
        self,
        image: np.ndarray,
        depth: Optional[np.ndarray] = None,
        occupancy: Optional[np.ndarray] = None,
        semantic: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, ...]:
        """Apply data augmentation."""
        if self.augmentation is None:
            return image, depth, occupancy, semantic

        aug = self.augmentation

        # Horizontal flip
        if aug.horizontal_flip and random.random() > 0.5:
            image = np.fliplr(image).copy()
            if depth is not None:
                depth = np.fliplr(depth).copy()
            if occupancy is not None:
                occupancy = np.flip(occupancy, axis=-1).copy()
            if semantic is not None:
                semantic = np.flip(semantic, axis=-1).copy()

        # Color jitter (image only)
        if aug.color_jitter:
            image = self._color_jitter(
                image, aug.brightness, aug.contrast,
                aug.saturation, aug.hue
            )

        # Random crop
        if aug.random_crop:
            image, depth = self._random_crop(
                image, depth, aug.crop_size
            )

        return image, depth, occupancy, semantic

    def _color_jitter(
        self,
        image: np.ndarray,
        brightness: float,
        contrast: float,
        saturation: float,
        hue: float
    ) -> np.ndarray:
        """Apply color jittering."""
        image = image.astype(np.float32)

        # Brightness
        if brightness > 0:
            factor = 1.0 + random.uniform(-brightness, brightness)
            image = image * factor

        # Contrast
        if contrast > 0:
            factor = 1.0 + random.uniform(-contrast, contrast)
            mean = image.mean()
            image = (image - mean) * factor + mean

        # Saturation
        if saturation > 0:
            factor = 1.0 + random.uniform(-saturation, saturation)
            gray = np.mean(image, axis=2, keepdims=True)
            image = gray + (image - gray) * factor

        # Clip to valid range
        image = np.clip(image, 0, 255)

        return image.astype(np.uint8)

    def _random_crop(
        self,
        image: np.ndarray,
        depth: Optional[np.ndarray],
        crop_size: Tuple[int, int]
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Random crop image and depth."""
        h, w = image.shape[:2]
        ch, cw = crop_size

        if h < ch or w < cw:
            # Resize up if image is too small
            scale = max(ch / h, cw / w) * 1.1
            new_h, new_w = int(h * scale), int(w * scale)
            image = cv2.resize(image, (new_w, new_h))
            if depth is not None:
                depth = cv2.resize(depth, (new_w, new_h))
            h, w = new_h, new_w

        # Random crop position
        y = random.randint(0, h - ch)
        x = random.randint(0, w - cw)

        image = image[y:y+ch, x:x+cw]
        if depth is not None:
            depth = depth[y:y+ch, x:x+cw]

        return image, depth

    def normalize_image(self, image: np.ndarray) -> torch.Tensor:
        """Normalize image to [0, 1] and convert to tensor."""
        image = image.astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)  # HWC -> CHW
        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = (image - mean) / std
        return image


class SemanticKITTIDataset(BaseOccupancyDataset):
    """
    SemanticKITTI dataset for occupancy prediction.

    Loads RGB images, depth from LiDAR projection, and semantic
    occupancy labels from voxelized point clouds.

    Args:
        data_dir: Path to SemanticKITTI dataset
        split: 'train', 'val', or 'test'
        sequences: List of sequence numbers (default: standard splits)
        **kwargs: Additional arguments for BaseOccupancyDataset

    Dataset structure expected:
        data_dir/
            dataset/
                sequences/
                    00/
                        image_2/
                        velodyne/
                        labels/
                        calib.txt
                    ...
            voxels/
                00/
                    000000.npy (voxelized labels)
                    ...
    """

    # Standard splits
    TRAIN_SEQUENCES = ['00', '01', '02', '03', '04', '05', '06', '07', '09', '10']
    VAL_SEQUENCES = ['08']
    TEST_SEQUENCES = ['11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21']

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        sequences: Optional[List[str]] = None,
        use_depth: bool = True,
        **kwargs
    ):
        super().__init__(data_dir, split, **kwargs)

        self.use_depth = use_depth

        # Determine sequences
        if sequences is None:
            if split == 'train':
                sequences = self.TRAIN_SEQUENCES
            elif split == 'val':
                sequences = self.VAL_SEQUENCES
            else:
                sequences = self.TEST_SEQUENCES

        # Load samples
        self._load_samples(sequences)

    def _load_samples(self, sequences: List[str]):
        """Load sample paths for all sequences."""
        self.samples = []

        for seq in sequences:
            seq_path = self.data_dir / 'dataset' / 'sequences' / seq
            image_path = seq_path / 'image_2'
            voxel_path = self.data_dir / 'voxels' / seq

            if not image_path.exists():
                print(f"Warning: Sequence {seq} not found at {image_path}")
                continue

            # Get all frames
            image_files = sorted(glob.glob(str(image_path / '*.png')))

            for img_file in image_files:
                frame_id = Path(img_file).stem

                sample = {
                    'image': img_file,
                    'sequence': seq,
                    'frame_id': frame_id
                }

                # Velodyne (for depth projection)
                velodyne_file = seq_path / 'velodyne' / f'{frame_id}.bin'
                if velodyne_file.exists():
                    sample['velodyne'] = str(velodyne_file)

                # Calibration
                calib_file = seq_path / 'calib.txt'
                if calib_file.exists():
                    sample['calib'] = str(calib_file)

                # Voxel labels
                voxel_file = voxel_path / f'{frame_id}.npy'
                if voxel_file.exists():
                    sample['voxel'] = str(voxel_file)

                self.samples.append(sample)

        print(f"Loaded {len(self.samples)} samples for {self.split} split")

    def _load_calib(self, calib_path: str) -> Dict[str, np.ndarray]:
        """Load calibration matrices."""
        calib = {}
        with open(calib_path, 'r') as f:
            for line in f:
                if ':' in line:
                    key, value = line.split(':', 1)
                    calib[key.strip()] = np.array(
                        [float(x) for x in value.split()]
                    )
        return calib

    def _project_lidar_to_image(
        self,
        points: np.ndarray,
        calib: Dict[str, np.ndarray],
        image_size: Tuple[int, int]
    ) -> np.ndarray:
        """Project LiDAR points to image plane to create depth map."""
        # Get projection matrices
        P2 = calib.get('P2', np.eye(3, 4).flatten()).reshape(3, 4)
        Tr = calib.get('Tr', np.eye(4).flatten()[:12]).reshape(3, 4)
        Tr = np.vstack([Tr, [0, 0, 0, 1]])

        # Points: N x 4 (x, y, z, intensity)
        xyz = points[:, :3]
        ones = np.ones((xyz.shape[0], 1))
        xyz_hom = np.hstack([xyz, ones])

        # Transform to camera coordinates
        cam_coords = (Tr @ xyz_hom.T).T[:, :3]

        # Filter points behind camera
        valid = cam_coords[:, 2] > 0
        cam_coords = cam_coords[valid]

        # Project to image
        cam_hom = np.hstack([cam_coords, np.ones((cam_coords.shape[0], 1))])
        img_coords = (P2 @ cam_hom.T).T
        img_coords = img_coords[:, :2] / (img_coords[:, 2:3] + 1e-8)

        # Create depth map
        h, w = image_size
        depth_map = np.zeros((h, w), dtype=np.float32)

        # Filter points within image bounds
        valid = (
            (img_coords[:, 0] >= 0) & (img_coords[:, 0] < w) &
            (img_coords[:, 1] >= 0) & (img_coords[:, 1] < h)
        )
        img_coords = img_coords[valid].astype(np.int32)
        depths = cam_coords[valid, 2]

        # Assign depths (use min depth for overlapping points)
        for (u, v), d in zip(img_coords, depths):
            if depth_map[v, u] == 0 or d < depth_map[v, u]:
                depth_map[v, u] = d

        return depth_map

    def _load_voxel_labels(
        self,
        voxel_path: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Load voxel occupancy and semantic labels."""
        voxels = np.load(voxel_path)

        # Assume voxels are stored as semantic labels
        # 0 = empty, 1-19 = semantic classes
        semantic = voxels.astype(np.int64)
        occupancy = (semantic > 0).astype(np.float32)

        # Map to learning labels
        mapped_semantic = np.zeros_like(semantic)
        for orig, new in SEMANTICKITTI_LEARNING_MAP.items():
            mapped_semantic[semantic == orig] = new

        return occupancy, mapped_semantic

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        sample = self.samples[idx]

        # Load image
        image = self.load_image(sample['image'])

        # Load depth from LiDAR projection
        depth = None
        if self.use_depth and 'velodyne' in sample and 'calib' in sample:
            points = np.fromfile(sample['velodyne'], dtype=np.float32).reshape(-1, 4)
            calib = self._load_calib(sample['calib'])
            depth = self._project_lidar_to_image(points, calib, image.shape[:2])
            # Resize depth to target size
            depth = cv2.resize(depth, (self.image_size[1], self.image_size[0]))

        # Load voxel labels
        if 'voxel' in sample:
            occupancy, semantic = self._load_voxel_labels(sample['voxel'])
        else:
            # Create dummy labels for test set
            occupancy = np.zeros(self.voxel_size, dtype=np.float32)
            semantic = np.zeros(self.voxel_size, dtype=np.int64)

        # Apply augmentation
        image, depth, occupancy, semantic = self.apply_augmentation(
            image, depth, occupancy, semantic
        )

        # Resize image to target size
        image = cv2.resize(image, (self.image_size[1], self.image_size[0]))

        # Convert to tensors
        image_tensor = self.normalize_image(image)

        result = {
            'image': image_tensor,
            'occupancy': torch.from_numpy(occupancy),
            'semantic': torch.from_numpy(semantic),
            'frame_id': sample['frame_id'],
            'sequence': sample['sequence']
        }

        if depth is not None:
            result['depth'] = torch.from_numpy(depth).unsqueeze(0)

        return result


class NuScenesOccupancyDataset(BaseOccupancyDataset):
    """
    nuScenes Occupancy dataset for multi-camera 3D occupancy prediction.

    Loads multi-camera images and 3D occupancy labels from the
    nuScenes-Occupancy benchmark.

    Args:
        data_dir: Path to nuScenes dataset
        split: 'train', 'val', or 'test'
        camera_names: List of camera names to use
        **kwargs: Additional arguments for BaseOccupancyDataset

    Dataset structure expected:
        data_dir/
            samples/
                CAM_FRONT/
                CAM_FRONT_LEFT/
                ...
            gts/
                <sample_token>.npy
            v1.0-trainval/
                sample.json
                ...
    """

    CAMERA_NAMES = [
        'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
        'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
    ]

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        camera_names: Optional[List[str]] = None,
        **kwargs
    ):
        super().__init__(data_dir, split, **kwargs)

        self.camera_names = camera_names or self.CAMERA_NAMES
        self._load_samples()

    def _load_samples(self):
        """Load sample metadata from nuScenes format."""
        self.samples = []

        # Try to load from annotations
        ann_path = self.data_dir / 'v1.0-trainval' / 'sample.json'

        if ann_path.exists():
            with open(ann_path) as f:
                samples = json.load(f)

            for sample in samples:
                sample_info = {
                    'token': sample['token'],
                    'cameras': {}
                }

                # Add camera paths
                for cam_name in self.camera_names:
                    cam_path = self.data_dir / 'samples' / cam_name
                    # Find image for this sample
                    pattern = f"*{sample['token'][:8]}*.jpg"
                    matches = list(cam_path.glob(pattern))
                    if matches:
                        sample_info['cameras'][cam_name] = str(matches[0])

                # Add ground truth path
                gt_path = self.data_dir / 'gts' / f"{sample['token']}.npy"
                if gt_path.exists():
                    sample_info['voxel'] = str(gt_path)

                if sample_info['cameras']:
                    self.samples.append(sample_info)
        else:
            # Fallback: Load from directory structure
            gt_dir = self.data_dir / 'gts'
            if gt_dir.exists():
                for gt_file in sorted(gt_dir.glob('*.npy')):
                    token = gt_file.stem
                    sample_info = {
                        'token': token,
                        'voxel': str(gt_file),
                        'cameras': {}
                    }

                    for cam_name in self.camera_names:
                        cam_dir = self.data_dir / 'samples' / cam_name
                        matches = list(cam_dir.glob(f'*{token[:8]}*.jpg'))
                        if matches:
                            sample_info['cameras'][cam_name] = str(matches[0])

                    if sample_info['cameras']:
                        self.samples.append(sample_info)

        print(f"Loaded {len(self.samples)} samples for {self.split} split")

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample with multi-camera images."""
        sample = self.samples[idx]

        # Load all camera images
        images = {}
        for cam_name in self.camera_names:
            if cam_name in sample['cameras']:
                img = self.load_image(sample['cameras'][cam_name])
                img = cv2.resize(img, (self.image_size[1], self.image_size[0]))

                # Apply augmentation (same for all cameras)
                if self.augmentation and self.split == 'train':
                    img, _, _, _ = self.apply_augmentation(img, None, None, None)

                images[cam_name] = self.normalize_image(img)

        # Load voxel labels
        if 'voxel' in sample:
            voxels = np.load(sample['voxel'])
            semantic = voxels.astype(np.int64)
            occupancy = (semantic > 0).astype(np.float32)
        else:
            occupancy = np.zeros(self.voxel_size, dtype=np.float32)
            semantic = np.zeros(self.voxel_size, dtype=np.int64)

        result = {
            'images': images,
            'occupancy': torch.from_numpy(occupancy),
            'semantic': torch.from_numpy(semantic),
            'token': sample['token']
        }

        # Stack camera images for convenience
        if images:
            result['image'] = torch.stack([
                images.get(cam, torch.zeros(3, *self.image_size))
                for cam in self.camera_names
            ])

        return result


class SyntheticOccupancyDataset(Dataset):
    """
    Synthetic dataset for testing and development.

    Generates random images and occupancy labels for testing
    the training pipeline without real data.

    Args:
        num_samples: Number of samples to generate
        image_size: Image dimensions (H, W)
        voxel_size: Voxel grid dimensions (D, H, W)
        num_classes: Number of semantic classes
    """

    def __init__(
        self,
        num_samples: int = 1000,
        image_size: Tuple[int, int] = (256, 256),
        voxel_size: Tuple[int, int, int] = (16, 64, 64),
        num_classes: int = 17
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.voxel_size = voxel_size
        self.num_classes = num_classes

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Generate random sample."""
        # Random image
        image = torch.randn(3, *self.image_size)

        # Random depth
        depth = torch.rand(1, *self.image_size) * 50  # 0-50m

        # Random occupancy (sparse)
        occupancy = torch.rand(*self.voxel_size) > 0.9
        occupancy = occupancy.float()

        # Random semantics
        semantic = torch.randint(0, self.num_classes, self.voxel_size)
        semantic = semantic * occupancy.long()  # Only where occupied

        return {
            'image': image,
            'depth': depth,
            'occupancy': occupancy,
            'semantic': semantic,
            'frame_id': str(idx)
        }


def create_dataloaders(
    data_dir: str,
    dataset_type: str = 'semantickitti',
    batch_size: int = 8,
    num_workers: int = 4,
    image_size: Tuple[int, int] = (256, 256),
    voxel_size: Tuple[int, int, int] = (16, 64, 64),
    augmentation: Optional[OccupancyAugmentation] = None,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation data loaders.

    Args:
        data_dir: Path to dataset
        dataset_type: 'semantickitti', 'nuscenes', or 'synthetic'
        batch_size: Batch size
        num_workers: Number of data loading workers
        image_size: Target image size
        voxel_size: Target voxel size
        augmentation: Optional augmentation config
        pin_memory: Pin memory for faster GPU transfer

    Returns:
        Tuple of (train_loader, val_loader)
    """
    if augmentation is None:
        augmentation = OccupancyAugmentation()

    if dataset_type == 'semantickitti':
        train_dataset = SemanticKITTIDataset(
            data_dir, split='train',
            image_size=image_size,
            voxel_size=voxel_size,
            augmentation=augmentation
        )
        val_dataset = SemanticKITTIDataset(
            data_dir, split='val',
            image_size=image_size,
            voxel_size=voxel_size,
            augmentation=None
        )
    elif dataset_type == 'nuscenes':
        train_dataset = NuScenesOccupancyDataset(
            data_dir, split='train',
            image_size=image_size,
            voxel_size=voxel_size,
            augmentation=augmentation
        )
        val_dataset = NuScenesOccupancyDataset(
            data_dir, split='val',
            image_size=image_size,
            voxel_size=voxel_size,
            augmentation=None
        )
    elif dataset_type == 'synthetic':
        train_dataset = SyntheticOccupancyDataset(
            num_samples=1000,
            image_size=image_size,
            voxel_size=voxel_size
        )
        val_dataset = SyntheticOccupancyDataset(
            num_samples=100,
            image_size=image_size,
            voxel_size=voxel_size
        )
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader


if __name__ == '__main__':
    # Test synthetic dataset
    print("Testing SyntheticOccupancyDataset...")

    dataset = SyntheticOccupancyDataset(
        num_samples=100,
        image_size=(256, 256),
        voxel_size=(16, 64, 64),
        num_classes=17
    )

    sample = dataset[0]
    print(f"  Image: {sample['image'].shape}")
    print(f"  Depth: {sample['depth'].shape}")
    print(f"  Occupancy: {sample['occupancy'].shape}")
    print(f"  Semantic: {sample['semantic'].shape}")

    # Test data loader
    print("\nTesting DataLoader...")
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))

    print(f"  Batch image: {batch['image'].shape}")
    print(f"  Batch occupancy: {batch['occupancy'].shape}")
    print(f"  Batch semantic: {batch['semantic'].shape}")

    # Test create_dataloaders with synthetic
    print("\nTesting create_dataloaders...")
    train_loader, val_loader = create_dataloaders(
        data_dir='.',
        dataset_type='synthetic',
        batch_size=8
    )

    print(f"  Train loader: {len(train_loader)} batches")
    print(f"  Val loader: {len(val_loader)} batches")

    print("\nAll dataset tests passed!")
