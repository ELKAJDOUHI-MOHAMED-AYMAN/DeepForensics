"""
DFDC Competition DeepFake Classifier.
Adapted from Selim Seferbekov's winning DFDC solution.
Uses tf_efficientnet_b7_ns backbone with single sigmoid output.
"""
import re
import torch
import torch.nn as nn
from timm.models.efficientnet import tf_efficientnet_b7_ns
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.linear import Linear
from torch.nn.modules.pooling import AdaptiveAvgPool2d
from typing import Optional
from pathlib import Path


class DeepFakeClassifier(nn.Module):
    """
    DFDC Competition DeepFake Classifier.
    
    Architecture:
    - Backbone: tf_efficientnet_b7_ns (NoisyStudent)
    - Global Average Pooling
    - Dropout
    - Linear(2560, 1) -> sigmoid for binary classification
    
    Output: single logit (positive = fake, negative = real)
    """

    def __init__(self, dropout_rate=0.0) -> None:
        super().__init__()
        self.encoder = tf_efficientnet_b7_ns(pretrained=False, drop_path_rate=0.2)
        self.avg_pool = AdaptiveAvgPool2d((1, 1))
        self.dropout = Dropout(dropout_rate)
        self.fc = Linear(2560, 1)

    def forward(self, x):
        x = self.encoder.forward_features(x)
        x = self.avg_pool(x).flatten(1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str,
        device: Optional[str] = None,
    ) -> 'DeepFakeClassifier':
        """Load model from DFDC competition checkpoint."""
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading DFDC checkpoint from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        
        # Create model
        model = cls()
        
        # Handle state dict - remove 'module.' prefix if present (DataParallel)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
        
        # Remove 'module.' prefix from DataParallel
        state_dict = {re.sub(r'^module\.', '', k): v for k, v in state_dict.items()}
        
        model.load_state_dict(state_dict, strict=True)
        model.to(device)
        model.eval()
        
        print("DFDC checkpoint loaded successfully!")
        return model


def create_dfdc_detector(
    checkpoint_path: str,
    device: Optional[str] = None,
) -> DeepFakeClassifier:
    """
    Factory function to create a DFDC detector.
    
    Args:
        checkpoint_path: Path to the DFDC competition checkpoint
        device: Device to use
    
    Returns:
        Loaded DeepFakeClassifier model
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"DFDC checkpoint not found: {checkpoint_path}")
    
    return DeepFakeClassifier.load_from_checkpoint(checkpoint_path, device=device)
