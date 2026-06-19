"""
Training script for EfficientNet-B4 CNN Deepfake Detector.

Usage:
    python -m src.training.train_cnn --data_dir ./data --epochs 50 --batch_size 32

Example dataset structure:
    data/
    ├── train/
    │   ├── real/
    │   └── fake/
    ├── val/
    │   ├── real/
    │   └── fake/
    └── test/
        ├── real/
        └── fake/
"""
import argparse
import torch
import torch.nn as nn
from pathlib import Path
import json
import matplotlib.pyplot as plt

from src.models.cnn_detector import DeepfakeCNN
from src.training.dataset import DeepfakeDataset, create_dataloaders
from src.training.trainer import DeepfakeTrainer, create_optimizer, create_scheduler


def parse_args():
    parser = argparse.ArgumentParser(description='Train CNN Deepfake Detector')

    # Data arguments
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to dataset directory')
    parser.add_argument('--image_size', type=int, default=380,
                        help='Input image size')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')

    # Model arguments
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='Use pretrained weights')
    parser.add_argument('--freeze_epochs', type=int, default=20,
                        help='Epochs to freeze backbone')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate')

    # Training settings
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--early_stopping', type=int, default=10,
                        help='Early stopping patience')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['cosine', 'step', 'plateau'],
                        help='Learning rate scheduler')

    # Output arguments
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--experiment_name', type=str, default='cnn_detector',
                        help='Experiment name for logging')

    # Debug arguments
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Max samples per class (for debugging)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    return parser.parse_args()


def plot_training_history(history: dict, save_path: str):
    """Plot and save training history."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Loss
    axes[0, 0].plot(history['train_loss'], label='Train')
    axes[0, 0].plot(history['val_loss'], label='Validation')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train')
    axes[0, 1].plot(history['val_acc'], label='Validation')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # F1 Score
    axes[1, 0].plot(history['val_f1'], label='Validation F1')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1 Score')
    axes[1, 0].set_title('Validation F1 Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Learning Rate
    axes[1, 1].plot(history['lr'], label='Learning Rate')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].set_yscale('log')
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Training history plot saved to {save_path}")


def main():
    args = parse_args()

    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Create checkpoint directory
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    config = vars(args)
    with open(checkpoint_dir / f'{args.experiment_name}_config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # Create data loaders
    print("\nLoading datasets...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        max_samples=args.max_samples
    )

    # Create model
    print("\nCreating model...")
    model = DeepfakeCNN(
        num_classes=2,
        pretrained=args.pretrained,
        dropout_rate=args.dropout,
        freeze_backbone=args.freeze_epochs > 0
    )

    print(f"Total parameters: {model.get_total_params():,}")
    print(f"Trainable parameters: {model.get_trainable_params():,}")

    # Create optimizer and scheduler
    optimizer = create_optimizer(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        optimizer_type='adamw'
    )

    scheduler = create_scheduler(
        optimizer,
        scheduler_type=args.scheduler,
        num_epochs=args.epochs
    )

    # Create loss function with class weights (if imbalanced)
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

    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    print("\nStarting training...")
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        early_stopping_patience=args.early_stopping,
        save_best=True,
        unfreeze_epoch=args.freeze_epochs if args.freeze_epochs > 0 else None
    )

    # Plot training history
    plot_training_history(
        history,
        str(checkpoint_dir / f'{args.experiment_name}_history.png')
    )

    # Save training history
    with open(checkpoint_dir / f'{args.experiment_name}_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    # Final evaluation on test set
    print("\nEvaluating on test set...")
    test_metrics = trainer.validate(test_loader, epoch=0)
    print(f"\nTest Results:")
    print(f"  Accuracy: {test_metrics.accuracy:.4f}")
    print(f"  Precision: {test_metrics.precision:.4f}")
    print(f"  Recall: {test_metrics.recall:.4f}")
    print(f"  F1 Score: {test_metrics.f1_score:.4f}")
    print(f"  AUC: {test_metrics.auc:.4f}")

    # Save test results
    test_results = test_metrics.to_dict()
    with open(checkpoint_dir / f'{args.experiment_name}_test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)

    print(f"\nTraining complete! Checkpoints saved to {checkpoint_dir}")


if __name__ == '__main__':
    main()
