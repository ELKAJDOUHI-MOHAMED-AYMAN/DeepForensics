"""
Training utilities for Deepfake Detection models.
Includes training loops, metrics, and checkpoint management.
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
from tqdm import tqdm
import time
from dataclasses import dataclass, field


@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    loss: float = 0.0
    accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    auc: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            'loss': self.loss,
            'accuracy': self.accuracy,
            'precision': self.precision,
            'recall': self.recall,
            'f1_score': self.f1_score,
            'auc': self.auc
        }


class DeepfakeTrainer:
    """
    Trainer class for deepfake detection models.

    Handles:
    - Training loop with progress tracking
    - Validation and metrics computation
    - Checkpoint saving/loading
    - Learning rate scheduling
    - Early stopping
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        criterion: nn.Module,
        device: Optional[str] = None,
        scheduler: Optional[_LRScheduler] = None,
        checkpoint_dir: str = 'checkpoints',
        experiment_name: str = 'deepfake_detector'
    ):
        """
        Initialize trainer.

        Args:
            model: Model to train
            optimizer: Optimizer
            criterion: Loss function
            device: Device to use
            scheduler: Learning rate scheduler
            checkpoint_dir: Directory for checkpoints
            experiment_name: Name for this experiment
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.scheduler = scheduler

        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name

        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.training_history: List[Dict[str, Any]] = []

        print(f"Training on device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> TrainingMetrics:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader
            epoch: Current epoch number

        Returns:
            Training metrics for this epoch
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Backward pass
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            # Metrics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

        # Compute metrics
        metrics = self._compute_metrics(
            np.array(all_preds),
            np.array(all_labels),
            total_loss / len(train_loader)
        )

        return metrics

    def validate(
        self,
        val_loader: DataLoader,
        epoch: int
    ) -> TrainingMetrics:
        """
        Validate the model.

        Args:
            val_loader: Validation data loader
            epoch: Current epoch number

        Returns:
            Validation metrics
        """
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []

        pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')

        with torch.no_grad():
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()

                probs = torch.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())

        # Compute metrics
        metrics = self._compute_metrics(
            np.array(all_preds),
            np.array(all_labels),
            total_loss / len(val_loader),
            probs=np.array(all_probs)
        )

        return metrics

    def _compute_metrics(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        loss: float,
        probs: Optional[np.ndarray] = None
    ) -> TrainingMetrics:
        """Compute classification metrics."""
        # Accuracy
        accuracy = (predictions == labels).mean()

        # Precision, Recall, F1
        tp = ((predictions == 1) & (labels == 1)).sum()
        fp = ((predictions == 1) & (labels == 0)).sum()
        fn = ((predictions == 0) & (labels == 1)).sum()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        # AUC
        auc = 0.0
        if probs is not None:
            try:
                from sklearn.metrics import roc_auc_score
                auc = roc_auc_score(labels, probs)
            except:
                pass

        return TrainingMetrics(
            loss=loss,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1,
            auc=auc
        )

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        early_stopping_patience: int = 10,
        save_best: bool = True,
        unfreeze_epoch: Optional[int] = None
    ) -> Dict[str, List[float]]:
        """
        Full training loop.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs to train
            early_stopping_patience: Epochs to wait before early stopping
            save_best: Whether to save best model
            unfreeze_epoch: Epoch at which to unfreeze backbone

        Returns:
            Training history
        """
        patience_counter = 0
        start_time = time.time()

        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'val_auc': [],
            'lr': []
        }

        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        print("-" * 60)

        for epoch in range(1, num_epochs + 1):
            self.current_epoch = epoch

            # Unfreeze backbone at specified epoch
            if unfreeze_epoch and epoch == unfreeze_epoch:
                if hasattr(self.model, 'unfreeze_backbone'):
                    self.model.unfreeze_backbone()
                    print(f"Unfroze backbone at epoch {epoch}")

            # Train
            train_metrics = self.train_epoch(train_loader, epoch)

            # Validate
            val_metrics = self.validate(val_loader, epoch)

            # Update scheduler
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics.loss)
                else:
                    self.scheduler.step()

            # Record history
            history['train_loss'].append(train_metrics.loss)
            history['train_acc'].append(train_metrics.accuracy)
            history['val_loss'].append(val_metrics.loss)
            history['val_acc'].append(val_metrics.accuracy)
            history['val_f1'].append(val_metrics.f1_score)
            history['val_auc'].append(val_metrics.auc)
            history['lr'].append(current_lr)

            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"  Train - Loss: {train_metrics.loss:.4f}, Acc: {train_metrics.accuracy:.4f}")
            print(f"  Val   - Loss: {val_metrics.loss:.4f}, Acc: {val_metrics.accuracy:.4f}, "
                  f"F1: {val_metrics.f1_score:.4f}, AUC: {val_metrics.auc:.4f}")
            print(f"  LR: {current_lr:.6f}")

            # Save best model
            is_best = val_metrics.accuracy > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics.accuracy
                self.best_val_loss = val_metrics.loss
                patience_counter = 0

                if save_best:
                    self.save_checkpoint(
                        f'{self.experiment_name}_best.pth',
                        val_metrics.to_dict()
                    )
                    print(f"  Saved new best model (acc: {val_metrics.accuracy:.4f})")
            else:
                patience_counter += 1

            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

            # Save periodic checkpoint
            if epoch % 10 == 0:
                self.save_checkpoint(
                    f'{self.experiment_name}_epoch{epoch}.pth',
                    val_metrics.to_dict()
                )

        # Training complete
        elapsed = time.time() - start_time
        print(f"\nTraining completed in {elapsed/60:.2f} minutes")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")

        # Save final model
        self.save_checkpoint(
            f'{self.experiment_name}_final.pth',
            val_metrics.to_dict()
        )

        return history

    def save_checkpoint(
        self,
        filename: str,
        metrics: Optional[Dict[str, float]] = None
    ):
        """Save a checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_val_loss': self.best_val_loss,
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        if metrics is not None:
            checkpoint['metrics'] = metrics

        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)

    def load_checkpoint(self, filename: str):
        """Load a checkpoint."""
        path = self.checkpoint_dir / filename
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint.get('epoch', 0)
        self.best_val_acc = checkpoint.get('best_val_acc', 0.0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        print(f"Loaded checkpoint from {path}")
        print(f"  Epoch: {self.current_epoch}, Best Val Acc: {self.best_val_acc:.4f}")


def create_optimizer(
    model: nn.Module,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    optimizer_type: str = 'adamw'
) -> Optimizer:
    """
    Create optimizer with optional differential learning rates.

    Args:
        model: Model to optimize
        lr: Base learning rate
        weight_decay: Weight decay
        optimizer_type: Type of optimizer ('adam', 'adamw', 'sgd')

    Returns:
        Configured optimizer
    """
    # Separate backbone and classifier parameters
    if hasattr(model, 'backbone') and hasattr(model, 'classifier'):
        param_groups = [
            {'params': model.backbone.parameters(), 'lr': lr / 10},
            {'params': model.classifier.parameters(), 'lr': lr}
        ]
    else:
        param_groups = model.parameters()

    if optimizer_type == 'adamw':
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'adam':
        return torch.optim.Adam(param_groups, lr=lr, weight_decay=weight_decay)
    elif optimizer_type == 'sgd':
        return torch.optim.SGD(param_groups, lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)


def create_scheduler(
    optimizer: Optimizer,
    scheduler_type: str = 'cosine',
    num_epochs: int = 50,
    **kwargs
) -> _LRScheduler:
    """
    Create learning rate scheduler.

    Args:
        optimizer: Optimizer
        scheduler_type: Type of scheduler
        num_epochs: Total number of epochs
        **kwargs: Additional scheduler arguments

    Returns:
        Configured scheduler
    """
    if scheduler_type == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=1e-6
        )
    elif scheduler_type == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=kwargs.get('step_size', 10), gamma=0.1
        )
    elif scheduler_type == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
    elif scheduler_type == 'onecycle':
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=kwargs.get('max_lr', 0.01),
            epochs=num_epochs,
            steps_per_epoch=kwargs.get('steps_per_epoch', 100)
        )
    else:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=1e-6
        )
