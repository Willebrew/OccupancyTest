#!/bin/bash
#
# Training Script for Lightweight Occupancy Network
#
# Usage:
#   ./train.sh --config base --data /path/to/semantickitti
#   ./train.sh --config tiny --data /path/to/data --epochs 80
#   ./train.sh --distill --teacher checkpoints/best.pt --student tiny
#

set -e

# Default values
CONFIG="base"
DATA_DIR=""
EPOCHS=60
BATCH_SIZE=8
LR=0.001
SAVE_DIR="./checkpoints"
NUM_WORKERS=4
DEVICE="cuda"
USE_AMP="true"
USE_WANDB="false"
WANDB_PROJECT="occupancy-network"
RESUME=""
DISTILL="false"
TEACHER_PATH=""
STUDENT_CONFIG="tiny"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --data)
            DATA_DIR="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lr)
            LR="$2"
            shift 2
            ;;
        --save-dir)
            SAVE_DIR="$2"
            shift 2
            ;;
        --workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --no-amp)
            USE_AMP="false"
            shift
            ;;
        --wandb)
            USE_WANDB="true"
            shift
            ;;
        --wandb-project)
            WANDB_PROJECT="$2"
            shift 2
            ;;
        --resume)
            RESUME="$2"
            shift 2
            ;;
        --distill)
            DISTILL="true"
            shift
            ;;
        --teacher)
            TEACHER_PATH="$2"
            shift 2
            ;;
        --student)
            STUDENT_CONFIG="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --config CONFIG       Model config: nano, tiny, base, large (default: base)"
            echo "  --data DIR            Path to dataset directory (required)"
            echo "  --epochs N            Number of training epochs (default: 60)"
            echo "  --batch-size N        Batch size (default: 8)"
            echo "  --lr RATE             Learning rate (default: 0.001)"
            echo "  --save-dir DIR        Checkpoint save directory (default: ./checkpoints)"
            echo "  --workers N           Number of data loading workers (default: 4)"
            echo "  --device DEVICE       Device: cuda, mps, cpu (default: cuda)"
            echo "  --no-amp              Disable mixed precision training"
            echo "  --wandb               Enable Weights & Biases logging"
            echo "  --wandb-project NAME  W&B project name"
            echo "  --resume PATH         Resume from checkpoint"
            echo ""
            echo "Distillation options:"
            echo "  --distill             Enable knowledge distillation"
            echo "  --teacher PATH        Path to teacher model checkpoint"
            echo "  --student CONFIG      Student model config (default: tiny)"
            echo ""
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Validate arguments
if [ -z "$DATA_DIR" ]; then
    echo "Error: --data is required"
    exit 1
fi

if [ "$DISTILL" = "true" ] && [ -z "$TEACHER_PATH" ]; then
    echo "Error: --teacher is required for distillation"
    exit 1
fi

# Print configuration
echo "=============================================="
echo "Lightweight Occupancy Network Training"
echo "=============================================="
echo "Configuration:"
echo "  Model config: $CONFIG"
echo "  Data directory: $DATA_DIR"
echo "  Epochs: $EPOCHS"
echo "  Batch size: $BATCH_SIZE"
echo "  Learning rate: $LR"
echo "  Save directory: $SAVE_DIR"
echo "  Device: $DEVICE"
echo "  Mixed precision: $USE_AMP"
echo "  W&B logging: $USE_WANDB"

if [ "$DISTILL" = "true" ]; then
    echo ""
    echo "Distillation mode:"
    echo "  Teacher: $TEACHER_PATH"
    echo "  Student config: $STUDENT_CONFIG"
fi

echo "=============================================="

# Create save directory
mkdir -p "$SAVE_DIR"

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Set PYTHONPATH
export PYTHONPATH="$PROJECT_DIR:$PYTHONPATH"

# Check CUDA availability
if [ "$DEVICE" = "cuda" ]; then
    python3 -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'" || {
        echo "Warning: CUDA not available, falling back to CPU"
        DEVICE="cpu"
    }
fi

# Run training
if [ "$DISTILL" = "true" ]; then
    # Distillation training
    echo ""
    echo "Starting distillation training..."
    python3 -c "
import sys
sys.path.insert(0, '$PROJECT_DIR')

from src.model import LightweightOccupancyNetwork, create_model
from src.dataset import create_dataloaders
from src.distillation import HierarchicalDistillationLoss, DistillationTrainer
import torch

# Load teacher
print('Loading teacher model...')
teacher = LightweightOccupancyNetwork.load('$TEACHER_PATH')

# Create student
print('Creating student model...')
student = create_model('$STUDENT_CONFIG', num_classes=teacher.num_classes)

# Create data loaders
print('Creating data loaders...')
train_loader, val_loader = create_dataloaders(
    data_dir='$DATA_DIR',
    batch_size=$BATCH_SIZE,
    num_workers=$NUM_WORKERS
)

# Create loss and optimizer
loss_fn = HierarchicalDistillationLoss(num_classes=teacher.num_classes)
optimizer = torch.optim.AdamW(student.parameters(), lr=$LR, weight_decay=0.01)

# Device
device = torch.device('$DEVICE')

# Train
trainer = DistillationTrainer(
    teacher=teacher,
    student=student,
    train_loader=train_loader,
    val_loader=val_loader,
    loss_fn=loss_fn,
    optimizer=optimizer,
    device=device,
    epochs=$EPOCHS,
    save_dir='$SAVE_DIR',
    use_amp=$USE_AMP
)

trainer.train()
print('Distillation complete!')
"

else
    # Standard training
    echo ""
    echo "Starting training..."
    python3 -c "
import sys
sys.path.insert(0, '$PROJECT_DIR')

from src.model import create_model
from src.dataset import create_dataloaders
from src.train import OccupancyTrainer, TrainingConfig
import torch

# Create config
config = TrainingConfig(
    model_config='$CONFIG',
    epochs=$EPOCHS,
    batch_size=$BATCH_SIZE,
    learning_rate=$LR,
    save_dir='$SAVE_DIR',
    use_amp=$( [ "$USE_AMP" = "true" ] && echo "True" || echo "False" ),
    use_wandb=$( [ "$USE_WANDB" = "true" ] && echo "True" || echo "False" ),
    wandb_project='$WANDB_PROJECT',
    $( [ -n "$RESUME" ] && echo "resume_from='$RESUME'," )
)

# Create model
print('Creating model...')
model = create_model('$CONFIG', num_classes=17)

# Create data loaders
print('Creating data loaders...')
train_loader, val_loader = create_dataloaders(
    data_dir='$DATA_DIR',
    batch_size=$BATCH_SIZE,
    num_workers=$NUM_WORKERS
)

# Device
device = torch.device('$DEVICE')

# Train
trainer = OccupancyTrainer(
    config=config,
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    device=device
)

trainer.train()
print('Training complete!')
"
fi

echo ""
echo "=============================================="
echo "Training complete!"
echo "Checkpoints saved to: $SAVE_DIR"
echo "=============================================="
