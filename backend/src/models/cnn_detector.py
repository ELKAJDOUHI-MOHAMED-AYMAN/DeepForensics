"""
CNN-based Deepfake Detector using EfficientNet-B4.
State-of-the-art architecture for image classification with transfer learning.
"""
import torch
import torch.nn as nn
import timm
from typing import Optional, Tuple
from pathlib import Path


class DeepfakeCNN(nn.Module):
    """
    EfficientNet-B4 based deepfake detector.

    Architecture:
    - Backbone: EfficientNet-B4 pretrained on ImageNet
    - Custom classifier head for binary classification (real/fake)

    EfficientNet-B4 properties:
    - Input size: 380x380
    - Output features: 1792
    - Parameters: ~19M
    """

    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        dropout_rate: float = 0.5,
        freeze_backbone: bool = False
    ):
        """
        Initialize the deepfake CNN detector.

        Args:
            num_classes: Number of output classes (2 for real/fake)
            pretrained: Whether to use ImageNet pretrained weights
            dropout_rate: Dropout probability for regularization
            freeze_backbone: Whether to freeze backbone weights initially
        """
        super().__init__()

        # Load EfficientNet-B4 backbone
        self.backbone = timm.create_model(
            'efficientnet_b4',
            pretrained=pretrained,
            num_classes=0  # Remove classifier, we'll add our own
        )

        # Get feature dimension from backbone
        self.feature_dim = 1792  # EfficientNet-B4 output dimension

        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(256, num_classes)
        )

        # Initialize classifier weights
        self._init_classifier_weights()

        # Optionally freeze backbone
        if freeze_backbone:
            self.freeze_backbone()

    def _init_classifier_weights(self):
        """Initialize classifier weights using Kaiming initialization."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor [batch_size, 3, 380, 380]

        Returns:
            logits: Output logits [batch_size, num_classes]
        """
        # Extract features from backbone
        features = self.backbone(x)  # [batch_size, 1792]

        # Classify
        logits = self.classifier(features)

        return logits

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features without classification.

        Args:
            x: Input tensor [batch_size, 3, 380, 380]

        Returns:
            features: Feature tensor [batch_size, 1792]
        """
        return self.backbone(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions.

        Args:
            x: Input tensor

        Returns:
            probabilities: Softmax probabilities [batch_size, num_classes]
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get class predictions and confidence.

        Args:
            x: Input tensor

        Returns:
            predictions: Class predictions [batch_size]
            confidence: Confidence scores [batch_size]
        """
        probs = self.predict_proba(x)
        confidence, predictions = probs.max(dim=1)
        return predictions, confidence

    def freeze_backbone(self):
        """Freeze backbone weights for transfer learning."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("Backbone weights frozen")

    def unfreeze_backbone(self):
        """Unfreeze backbone weights for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("Backbone weights unfrozen")

    def get_trainable_params(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_total_params(self) -> int:
        """Get total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str,
        device: Optional[str] = None,
        **kwargs
    ) -> 'DeepfakeCNN':
        """
        Load model from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
            device: Device to load model on
            **kwargs: Additional arguments for model initialization

        Returns:
            Loaded model
        """
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        # Get model config from checkpoint or use defaults
        model_config = checkpoint.get('model_config', {})
        model_config.update(kwargs)
        model_config['pretrained'] = False  # Don't load pretrained when loading checkpoint

        # Create model
        model = cls(**model_config)

        # Load state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.to(device)
        model.eval()

        return model

    def save_checkpoint(
        self,
        path: str,
        optimizer: Optional[torch.optim.Optimizer] = None,
        epoch: Optional[int] = None,
        metrics: Optional[dict] = None
    ):
        """
        Save model checkpoint.

        Args:
            path: Path to save checkpoint
            optimizer: Optimizer to save (optional)
            epoch: Current epoch (optional)
            metrics: Training metrics (optional)
        """
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'num_classes': self.classifier[-1].out_features,
            }
        }

        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()

        if epoch is not None:
            checkpoint['epoch'] = epoch

        if metrics is not None:
            checkpoint['metrics'] = metrics

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")


class DeepfakeCNNWithFeatures(DeepfakeCNN):
    """
    Extended CNN that also returns intermediate features for fusion.
    """

    def forward_with_features(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass returning both logits and features.

        Args:
            x: Input tensor

        Returns:
            logits: Classification logits
            features: Backbone features
        """
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits, features


def create_cnn_detector(
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: Optional[str] = None,
    **kwargs
) -> DeepfakeCNN:
    """
    Factory function to create a CNN detector.

    Args:
        pretrained: Use ImageNet pretrained weights
        checkpoint_path: Path to load weights from
        device: Device to use
        **kwargs: Additional model arguments

    Returns:
        Configured DeepfakeCNN model
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    if checkpoint_path and Path(checkpoint_path).exists():
        model = DeepfakeCNN.load_from_checkpoint(
            checkpoint_path, device=device, **kwargs
        )
    else:
        model = DeepfakeCNN(pretrained=pretrained, **kwargs)
        model.to(device)

    return model
