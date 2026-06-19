"""
Frequency Domain Analysis for Deepfake Detection.
Uses DCT (Discrete Cosine Transform) to detect GAN artifacts in frequency space.
"""
import torch
import torch.nn as nn
import numpy as np
from scipy.fftpack import dct, idct
from typing import Optional, Tuple, Union
from pathlib import Path


class DCTExtractor:
    """
    Discrete Cosine Transform feature extractor.

    DCT is effective for deepfake detection because:
    - GAN upsampling creates distinctive frequency artifacts
    - Compression artifacts leave traces in frequency domain
    - Deepfakes often have abnormal high-frequency patterns
    """

    def __init__(
        self,
        block_size: int = 8,
        num_coefficients: int = 64,
        channels: int = 3
    ):
        """
        Initialize DCT extractor.

        Args:
            block_size: Size of blocks for DCT computation (8x8 like JPEG)
            num_coefficients: Number of DCT coefficients to keep per block
            channels: Number of image channels
        """
        self.block_size = block_size
        self.num_coefficients = num_coefficients
        self.channels = channels

    def compute_dct_2d(self, block: np.ndarray) -> np.ndarray:
        """
        Compute 2D DCT on a block.

        Args:
            block: 2D array [H, W]

        Returns:
            DCT coefficients
        """
        return dct(dct(block.T, norm='ortho').T, norm='ortho')

    def compute_block_dct(
        self,
        image: Union[np.ndarray, torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute block-wise DCT for an image.

        Args:
            image: Image tensor [C, H, W] or [B, C, H, W]

        Returns:
            DCT features tensor
        """
        # Convert to numpy if tensor
        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy()

        # Handle batch dimension
        if image.ndim == 3:
            image = image[np.newaxis, ...]

        batch_size, channels, height, width = image.shape

        # Calculate number of blocks
        num_blocks_h = height // self.block_size
        num_blocks_w = width // self.block_size

        all_features = []

        for b in range(batch_size):
            batch_features = []

            for c in range(channels):
                channel_img = image[b, c]
                channel_dct = []

                for i in range(num_blocks_h):
                    for j in range(num_blocks_w):
                        # Extract block
                        block = channel_img[
                            i * self.block_size:(i + 1) * self.block_size,
                            j * self.block_size:(j + 1) * self.block_size
                        ]

                        # Compute DCT
                        dct_block = self.compute_dct_2d(block)

                        # Flatten and take top coefficients (zigzag order)
                        flat_dct = self._zigzag_flatten(dct_block)
                        channel_dct.append(flat_dct[:self.num_coefficients])

                batch_features.append(np.array(channel_dct))

            all_features.append(np.array(batch_features))

        return torch.from_numpy(np.array(all_features)).float()

    def extract_frequency_features(
        self,
        image: Union[np.ndarray, torch.Tensor]
    ) -> torch.Tensor:
        """
        Extract frequency features suitable for classification.

        Args:
            image: Image tensor [C, H, W] or [B, C, H, W]

        Returns:
            Flattened frequency features
        """
        dct_features = self.compute_block_dct(image)

        # Flatten all features
        if dct_features.dim() == 4:
            batch_size = dct_features.shape[0]
            return dct_features.view(batch_size, -1)
        else:
            return dct_features.view(-1)

    def compute_frequency_statistics(
        self,
        image: Union[np.ndarray, torch.Tensor]
    ) -> dict:
        """
        Compute statistical features from frequency domain.

        Args:
            image: Input image

        Returns:
            Dictionary of frequency statistics
        """
        dct_features = self.compute_block_dct(image)

        if dct_features.dim() == 4:
            dct_features = dct_features.squeeze(0)

        # Compute statistics
        stats = {
            'mean_dc': dct_features[:, :, 0].mean().item(),
            'mean_ac': dct_features[:, :, 1:].mean().item(),
            'std_dc': dct_features[:, :, 0].std().item(),
            'std_ac': dct_features[:, :, 1:].std().item(),
            'max_coefficient': dct_features.abs().max().item(),
            'energy_ratio': self._compute_energy_ratio(dct_features),
        }

        return stats

    def _zigzag_flatten(self, block: np.ndarray) -> np.ndarray:
        """
        Flatten 2D block in zigzag order (JPEG-style).
        """
        rows, cols = block.shape
        result = []

        for s in range(rows + cols - 1):
            if s % 2 == 0:
                for i in range(min(s, rows - 1), max(0, s - cols + 1) - 1, -1):
                    result.append(block[i, s - i])
            else:
                for i in range(max(0, s - cols + 1), min(s, rows - 1) + 1):
                    result.append(block[i, s - i])

        return np.array(result)

    def _compute_energy_ratio(self, dct_features: torch.Tensor) -> float:
        """Compute ratio of high to low frequency energy."""
        low_freq = dct_features[:, :, :self.num_coefficients // 4]
        high_freq = dct_features[:, :, self.num_coefficients // 4:]

        low_energy = (low_freq ** 2).sum()
        high_energy = (high_freq ** 2).sum()

        if low_energy > 0:
            return (high_energy / low_energy).item()
        return 0.0


class FrequencyCNN(nn.Module):
    """
    CNN operating on DCT frequency features for deepfake detection.

    This shallow network processes frequency-domain features and is
    designed to complement the spatial CNN (EfficientNet).
    """

    def __init__(
        self,
        input_dim: int = 2048,
        num_classes: int = 2,
        hidden_dim: int = 512,
        dropout_rate: float = 0.3
    ):
        """
        Initialize Frequency CNN.

        Args:
            input_dim: Dimension of input DCT features
            num_classes: Number of output classes
            hidden_dim: Hidden layer dimension
            dropout_rate: Dropout probability
        """
        super().__init__()

        self.input_dim = input_dim
        self.num_classes = num_classes

        # Feature transformation layers
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
        )

        # 1D CNN for pattern detection
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(256 + hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm1d,)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: DCT features [batch_size, input_dim]

        Returns:
            logits: Classification logits [batch_size, num_classes]
        """
        # Extract high-level features
        features = self.feature_extractor(x)  # [B, hidden_dim]

        # Apply 1D convolutions
        x_conv = x.unsqueeze(1)  # [B, 1, input_dim]
        conv_features = self.conv_layers(x_conv)  # [B, 256, 1]
        conv_features = conv_features.squeeze(-1)  # [B, 256]

        # Concatenate and classify
        combined = torch.cat([features, conv_features], dim=1)
        logits = self.classifier(combined)

        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Get probability predictions."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str,
        device: Optional[str] = None,
        **kwargs
    ) -> 'FrequencyCNN':
        """Load model from checkpoint."""
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        model_config = checkpoint.get('model_config', {})
        model_config.update(kwargs)

        model = cls(**model_config)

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
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'input_dim': self.input_dim,
                'num_classes': self.num_classes,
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


class FrequencyAnalyzer:
    """
    Complete frequency analysis pipeline combining DCT extraction and CNN classification.
    """

    def __init__(
        self,
        model: Optional[FrequencyCNN] = None,
        dct_extractor: Optional[DCTExtractor] = None,
        device: Optional[str] = None
    ):
        """
        Initialize frequency analyzer.

        Args:
            model: Pre-trained FrequencyCNN (optional)
            dct_extractor: DCT feature extractor (optional)
            device: Device to use
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.dct_extractor = dct_extractor or DCTExtractor()
        self.model = model

    def extract_features(
        self,
        image: Union[np.ndarray, torch.Tensor]
    ) -> torch.Tensor:
        """Extract DCT features from image."""
        return self.dct_extractor.extract_frequency_features(image)

    def analyze(
        self,
        image: Union[np.ndarray, torch.Tensor]
    ) -> Tuple[torch.Tensor, dict]:
        """
        Analyze image for deepfake artifacts in frequency domain.

        Args:
            image: Input image

        Returns:
            features: DCT features
            stats: Frequency statistics
        """
        features = self.extract_features(image)
        stats = self.dct_extractor.compute_frequency_statistics(image)
        return features, stats

    def predict(
        self,
        image: Union[np.ndarray, torch.Tensor]
    ) -> Tuple[bool, float, torch.Tensor]:
        """
        Predict if image is a deepfake using frequency analysis.

        Args:
            image: Input image

        Returns:
            is_deepfake: Prediction
            confidence: Confidence score
            logits: Raw logits
        """
        if self.model is None:
            raise ValueError("No model loaded for prediction")

        features = self.extract_features(image)
        features = features.to(self.device)

        if features.dim() == 1:
            features = features.unsqueeze(0)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(features)
            probs = torch.softmax(logits, dim=1)

        is_deepfake = probs[0, 1] > 0.5
        confidence = probs[0, 1].item() if is_deepfake else probs[0, 0].item()

        return bool(is_deepfake), confidence, logits


def create_frequency_analyzer(
    checkpoint_path: Optional[str] = None,
    device: Optional[str] = None,
    **kwargs
) -> FrequencyAnalyzer:
    """
    Factory function to create a frequency analyzer.

    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to use
        **kwargs: Additional arguments

    Returns:
        Configured FrequencyAnalyzer
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

    model = None
    if checkpoint_path and Path(checkpoint_path).exists():
        model = FrequencyCNN.load_from_checkpoint(checkpoint_path, device=device)

    return FrequencyAnalyzer(model=model, device=device)
