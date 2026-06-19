"""
Training script for Fusion Module.
Combines CNN and Frequency model predictions.

Usage:
    python -m src.training.train_fusion \
        --data_dir ./data \
        --cnn_checkpoint checkpoints/cnn_detector_best.pth \
        --freq_checkpoint checkpoints/frequency_detector_best.pth \
        --epochs 20
"""
import argparse
import torch
import torch.nn as nn
from pathlib import Path
import json
from tqdm import tqdm

from src.models.cnn_detector import DeepfakeCNN
from src.models.frequency_analyzer import FrequencyCNN, DCTExtractor
from src.models.fusion_module import FusionModule
from src.training.dataset import DeepfakeDataset
from src.training.trainer import create_optimizer, create_scheduler
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser(description='Train Fusion Module')

    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--cnn_checkpoint', type=str, required=True)
    parser.add_argument('--freq_checkpoint', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--fusion_method', type=str, default='learned',
                        choices=['weighted_average', 'learned', 'confidence'])
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    parser.add_argument('--experiment_name', type=str, default='fusion_module')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_samples', type=int, default=None)

    return parser.parse_args()


class FusionDataset(DeepfakeDataset):
    """Dataset that returns both image tensor and DCT features."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dct_extractor = DCTExtractor(block_size=8, num_coefficients=64)

    def __getitem__(self, idx):
        image, label = super().__getitem__(idx)
        dct_features = self.dct_extractor.extract_frequency_features(image)
        return image, dct_features, label


def compute_dct_input_dim(image_size: int = 380, block_size: int = 8, num_coefficients: int = 64, channels: int = 3):
    num_blocks_h = image_size // block_size
    num_blocks_w = image_size // block_size
    return channels * num_blocks_h * num_blocks_w * num_coefficients


def main():
    args = parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Load pre-trained models
    print("\nLoading pre-trained models...")

    # Load CNN model
    cnn_model = DeepfakeCNN.load_from_checkpoint(args.cnn_checkpoint, device=device)
    cnn_model.eval()
    for param in cnn_model.parameters():
        param.requires_grad = False
    print("CNN model loaded")

    # Load Frequency model
    input_dim = compute_dct_input_dim()
    freq_model = FrequencyCNN.load_from_checkpoint(args.freq_checkpoint, device=device)
    freq_model.eval()
    for param in freq_model.parameters():
        param.requires_grad = False
    print("Frequency model loaded")

    # Create fusion module
    fusion_module = FusionModule(method=args.fusion_method, num_classes=2)
    fusion_module.to(device)
    print(f"Fusion module created with method: {args.fusion_method}")

    # Create datasets
    print("\nLoading datasets...")
    train_dataset = FusionDataset(
        root_dir=args.data_dir,
        split='train',
        max_samples=args.max_samples
    )

    val_dataset = FusionDataset(
        root_dir=args.data_dir,
        split='val',
        max_samples=args.max_samples
    )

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

    # Optimizer and scheduler
    optimizer = create_optimizer(
        fusion_module,
        lr=args.lr,
        optimizer_type='adamw'
    )

    scheduler = create_scheduler(
        optimizer,
        scheduler_type='cosine',
        num_epochs=args.epochs
    )

    criterion = nn.CrossEntropyLoss()

    # Training loop
    print("\nStarting training...")
    best_val_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

    for epoch in range(1, args.epochs + 1):
        # Training
        fusion_module.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
        for images, dct_features, labels in pbar:
            images = images.to(device)
            dct_features = dct_features.to(device)
            labels = labels.to(device)

            # Get predictions from frozen models
            with torch.no_grad():
                cnn_logits = cnn_model(images)
                freq_logits = freq_model(dct_features)

            # Fusion
            optimizer.zero_grad()
            fused_logits = fusion_module(cnn_logits, freq_logits)
            loss = criterion(fused_logits, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = fused_logits.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * train_correct / train_total:.2f}%'
            })

        train_acc = train_correct / train_total
        train_loss = train_loss / len(train_loader)

        # Validation
        fusion_module.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, dct_features, labels in tqdm(val_loader, desc=f'Epoch {epoch} [Val]'):
                images = images.to(device)
                dct_features = dct_features.to(device)
                labels = labels.to(device)

                cnn_logits = cnn_model(images)
                freq_logits = freq_model(dct_features)
                fused_logits = fusion_module(cnn_logits, freq_logits)

                loss = criterion(fused_logits, labels)
                val_loss += loss.item()

                _, predicted = fused_logits.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = val_correct / val_total
        val_loss = val_loss / len(val_loader)

        # Update scheduler
        scheduler.step()

        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Print results
        print(f"\nEpoch {epoch}/{args.epochs}")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        # Get current fusion weights
        weights = fusion_module.get_weights()
        print(f"  Fusion Weights - CNN: {weights[0]:.3f}, Freq: {weights[1]:.3f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            fusion_module.save_checkpoint(
                str(checkpoint_dir / f'{args.experiment_name}_best.pth')
            )
            print(f"  Saved new best model (acc: {val_acc:.4f})")

    # Save final model
    fusion_module.save_checkpoint(
        str(checkpoint_dir / f'{args.experiment_name}_final.pth')
    )

    # Save history
    with open(checkpoint_dir / f'{args.experiment_name}_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Checkpoints saved to {checkpoint_dir}")


if __name__ == '__main__':
    main()
