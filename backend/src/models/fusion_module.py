"""
Fusion Module for combining CNN and Frequency analysis predictions.
Implements multiple fusion strategies for improved deepfake detection.
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple, Literal
from pathlib import Path


class FusionModule(nn.Module):
    """
    Fusion module for combining predictions from multiple models.

    Supports multiple fusion strategies:
    - weighted_average: Simple learnable weighted average
    - learned: Attention-based learned fusion
    - confidence: Confidence-weighted fusion
    """

    def __init__(
        self,
        method: Literal['weighted_average', 'learned', 'confidence'] = 'weighted_average',
        num_classes: int = 2,
        cnn_weight: float = 0.6,
        freq_weight: float = 0.4
    ):
        """
        Initialize fusion module.

        Args:
            method: Fusion method to use
            num_classes: Number of output classes
            cnn_weight: Initial weight for CNN predictions
            freq_weight: Initial weight for frequency predictions
        """
        super().__init__()

        self.method = method
        self.num_classes = num_classes

        if method == 'weighted_average':
            # Learnable weights
            self.cnn_weight = nn.Parameter(torch.tensor(cnn_weight))
            self.freq_weight = nn.Parameter(torch.tensor(freq_weight))

        elif method == 'learned':
            # Attention-based fusion
            self.attention = nn.Sequential(
                nn.Linear(num_classes * 2, 64),
                nn.ReLU(inplace=True),
                nn.Linear(64, 32),
                nn.ReLU(inplace=True),
                nn.Linear(32, 2),
                nn.Softmax(dim=1)
            )

        elif method == 'confidence':
            # Temperature parameter for confidence scaling
            self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        cnn_logits: torch.Tensor,
        freq_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Fuse predictions from CNN and frequency models.

        Args:
            cnn_logits: Logits from CNN model [batch_size, num_classes]
            freq_logits: Logits from frequency model [batch_size, num_classes]

        Returns:
            fused_logits: Combined predictions [batch_size, num_classes]
        """
        if self.method == 'weighted_average':
            return self._weighted_average_fusion(cnn_logits, freq_logits)
        elif self.method == 'learned':
            return self._learned_fusion(cnn_logits, freq_logits)
        elif self.method == 'confidence':
            return self._confidence_fusion(cnn_logits, freq_logits)
        else:
            # Default: simple average
            return (cnn_logits + freq_logits) / 2

    def _weighted_average_fusion(
        self,
        cnn_logits: torch.Tensor,
        freq_logits: torch.Tensor
    ) -> torch.Tensor:
        """Weighted average fusion with learnable weights."""
        # Normalize weights to sum to 1
        total_weight = self.cnn_weight.abs() + self.freq_weight.abs() + 1e-8
        w_cnn = self.cnn_weight.abs() / total_weight
        w_freq = self.freq_weight.abs() / total_weight

        return w_cnn * cnn_logits + w_freq * freq_logits

    def _learned_fusion(
        self,
        cnn_logits: torch.Tensor,
        freq_logits: torch.Tensor
    ) -> torch.Tensor:
        """Attention-based learned fusion."""
        # Concatenate logits
        combined = torch.cat([cnn_logits, freq_logits], dim=1)

        # Learn attention weights
        weights = self.attention(combined)  # [batch, 2]

        # Apply weights
        fused = (weights[:, 0:1] * cnn_logits + weights[:, 1:2] * freq_logits)

        return fused

    def _confidence_fusion(
        self,
        cnn_logits: torch.Tensor,
        freq_logits: torch.Tensor
    ) -> torch.Tensor:
        """Confidence-weighted fusion."""
        # Get probabilities with temperature scaling
        cnn_probs = torch.softmax(cnn_logits / self.temperature, dim=1)
        freq_probs = torch.softmax(freq_logits / self.temperature, dim=1)

        # Use max probability as confidence
        cnn_conf = cnn_probs.max(dim=1, keepdim=True)[0]
        freq_conf = freq_probs.max(dim=1, keepdim=True)[0]

        # Normalize confidences
        total_conf = cnn_conf + freq_conf + 1e-8

        # Weight by confidence
        fused_probs = (cnn_conf / total_conf) * cnn_probs + \
                      (freq_conf / total_conf) * freq_probs

        # Convert back to logits (approximate)
        return torch.log(fused_probs + 1e-8)

    def get_weights(self) -> Tuple[float, float]:
        """Get current fusion weights."""
        if self.method == 'weighted_average':
            total = self.cnn_weight.abs() + self.freq_weight.abs() + 1e-8
            return (
                (self.cnn_weight.abs() / total).item(),
                (self.freq_weight.abs() / total).item()
            )
        return (0.5, 0.5)

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str,
        device: Optional[str] = None
    ) -> 'FusionModule':
        """Load fusion module from checkpoint."""
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        model_config = checkpoint.get('model_config', {})
        model = cls(**model_config)

        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.to(device)
        model.eval()

        return model

    def save_checkpoint(self, path: str):
        """Save fusion module checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'method': self.method,
                'num_classes': self.num_classes,
            }
        }

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)


class MultiModalFusion(nn.Module):
    """
    Advanced multi-modal fusion with feature-level combination.

    This module can fuse features from multiple sources before classification,
    allowing for more complex interactions between modalities.
    """

    def __init__(
        self,
        cnn_feature_dim: int = 1792,
        freq_feature_dim: int = 512,
        hidden_dim: int = 512,
        num_classes: int = 2,
        dropout_rate: float = 0.5
    ):
        """
        Initialize multi-modal fusion.

        Args:
            cnn_feature_dim: Dimension of CNN features
            freq_feature_dim: Dimension of frequency features
            hidden_dim: Hidden layer dimension
            num_classes: Number of output classes
            dropout_rate: Dropout probability
        """
        super().__init__()

        self.cnn_feature_dim = cnn_feature_dim
        self.freq_feature_dim = freq_feature_dim

        # Project features to common space
        self.cnn_projection = nn.Sequential(
            nn.Linear(cnn_feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate)
        )

        self.freq_projection = nn.Sequential(
            nn.Linear(freq_feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate)
        )

        # Cross-attention mechanism
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=dropout_rate,
            batch_first=True
        )

        # Fusion classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(
        self,
        cnn_features: torch.Tensor,
        freq_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass with feature-level fusion.

        Args:
            cnn_features: CNN backbone features [batch, cnn_feature_dim]
            freq_features: Frequency features [batch, freq_feature_dim]

        Returns:
            logits: Classification logits [batch, num_classes]
        """
        # Project to common space
        cnn_proj = self.cnn_projection(cnn_features)  # [B, hidden_dim]
        freq_proj = self.freq_projection(freq_features)  # [B, hidden_dim]

        # Add sequence dimension for attention
        cnn_seq = cnn_proj.unsqueeze(1)  # [B, 1, hidden_dim]
        freq_seq = freq_proj.unsqueeze(1)  # [B, 1, hidden_dim]

        # Cross-attention: CNN attends to frequency
        attended, _ = self.cross_attention(cnn_seq, freq_seq, freq_seq)
        attended = attended.squeeze(1)  # [B, hidden_dim]

        # Concatenate and classify
        combined = torch.cat([cnn_proj, attended], dim=1)
        logits = self.classifier(combined)

        return logits


class EnsembleFusion:
    """
    Ensemble fusion for combining multiple models.

    This is not a trainable module but a utility class for
    combining predictions at inference time.
    """

    def __init__(
        self,
        weights: Optional[list] = None,
        method: str = 'average'
    ):
        """
        Initialize ensemble fusion.

        Args:
            weights: Weights for each model (default: equal weights)
            method: Fusion method ('average', 'max', 'voting')
        """
        self.weights = weights
        self.method = method

    def fuse(self, predictions: list) -> torch.Tensor:
        """
        Fuse predictions from multiple models.

        Args:
            predictions: List of prediction tensors

        Returns:
            Fused prediction
        """
        if len(predictions) == 0:
            raise ValueError("No predictions to fuse")

        stacked = torch.stack(predictions, dim=0)

        if self.method == 'average':
            if self.weights is not None:
                weights = torch.tensor(self.weights, device=stacked.device)
                weights = weights / weights.sum()
                return (stacked * weights.view(-1, 1, 1)).sum(dim=0)
            return stacked.mean(dim=0)

        elif self.method == 'max':
            return stacked.max(dim=0)[0]

        elif self.method == 'voting':
            # Hard voting based on argmax
            votes = stacked.argmax(dim=-1)  # [num_models, batch]
            result = torch.zeros_like(predictions[0])
            for i in range(result.shape[0]):
                vote_counts = torch.bincount(votes[:, i], minlength=result.shape[1])
                result[i] = vote_counts.float() / len(predictions)
            return result

        else:
            return stacked.mean(dim=0)


def create_fusion_module(
    method: str = 'weighted_average',
    checkpoint_path: Optional[str] = None,
    device: Optional[str] = None,
    **kwargs
) -> FusionModule:
    """
    Factory function to create a fusion module.

    Args:
        method: Fusion method
        checkpoint_path: Path to checkpoint
        device: Device to use
        **kwargs: Additional arguments

    Returns:
        Configured FusionModule
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    if checkpoint_path and Path(checkpoint_path).exists():
        model = FusionModule.load_from_checkpoint(checkpoint_path, device=device)
    else:
        model = FusionModule(method=method, **kwargs)
        model.to(device)

    return model
