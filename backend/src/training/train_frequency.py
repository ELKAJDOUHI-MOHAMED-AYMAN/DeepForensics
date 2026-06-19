"""
Training script for Frequency-based Deepfake Detector.

Usage:
    python -m src.training.train_frequency --data_dir ./data --epochs 30
"""
import argparse
import torch
import torch.nn as nn
from pathlib import Path
import json
import numpy as np
from tqdm import tqdm

from src.models.frequency_analyzer import FrequencyCNN, DCTExtractor
from src.training.dataset import DeepfakeDataset
from src.training.trainer import DeepfakeTrainer, create_optimizer, create_scheduler
from torch.utils.data import DataLoader


class FrequencyDataset(DeepfakeDataset):
    """Dataset that extracts DCT features."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dct_extractor = DCTExtractor(block_size=8, num_coefficients=64)

    def __getitem__(self, idx):
        image, label = super().__getitem__(idx)

        # Extract DCT features
        dct_features = self.dct_extractor.extract_frequency_features(image)

        return dct_features, label


def parse_args():
    parser = argparse.ArgumentParser(description='Train Frequency Deepfake Detector')

    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--experiment_name', type=str, default='frequency_detector')
    parser.add_argument('--max_samples', type=int, default=None)

    return parser.parse_args()


def compute_dct_input_dim(image_size: int = 380, block_size: int = 8, num_coefficients: int = 64, channels: int = 3):
    """Compute the input dimension for the frequency CNN."""
    num_blocks_h = image_size // block_size
    num_blocks_w = image_size // block_size
    return channels * num_blocks_h * num_blocks_w * num_coefficients


def main():
    args = parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Compute input dimension
    input_dim = compute_dct_input_dim()
    print(f"DCT feature dimension: {input_dim}")

    # Create datasets
    print("\nLoading datasets...")
    train_dataset = FrequencyDataset(
        root_dir=args.data_dir,
        split='train',
        max_samples=args.max_samples
    )

    val_dataset = FrequencyDataset(
        root_dir=args.data_dir,
        split='val',
        max_samples=args.max_samples
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # Create model
    print("\nCreating model...")
    model = FrequencyCNN(
        input_dim=input_dim,
        num_classes=2,
        hidden_dim=args.hidden_dim,
        dropout_rate=args.dropout
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Create optimizer and scheduler
    optimizer = create_optimizer(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer_type='adamw'
    )

    scheduler = create_scheduler(
        optimizer,
        scheduler_type='cosine',
        num_epochs=args.epochs
    )

    criterion = nn.CrossEntropyLoss()

    # Create trainer
    trainer = DeepfakeTrainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        scheduler=scheduler,
        checkpoint_dir=args.checkpoint_dir,
        experiment_name=args.experiment_name
    )

    # Train
    print("\nStarting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        early_stopping_patience=10,
        save_best=True
    )

    # Save history
    with open(checkpoint_dir / f'{args.experiment_name}_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete! Checkpoints saved to {checkpoint_dir}")


if __name__ == '__main__':
    main()
