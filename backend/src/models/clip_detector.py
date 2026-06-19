"""
CLIP-based Universal Synthetic Image Detector.
Based on grip-unina/ClipBased-SyntheticImageDetection (2024).

Uses open_clip ViT-L-14 (CommonPool) frozen features + trained linear classifier.
Explicitly detects: DALL-E 3, Midjourney v5, Stable Diffusion, Firefly, GANs, etc.
"""
import torch
import torch.nn as nn
import open_clip
from typing import Optional
from pathlib import Path
from torchvision.transforms import CenterCrop, Resize, Compose, InterpolationMode, ToTensor, Normalize


# CLIP normalization
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_IMAGE_SIZE = 224


class ChannelLinear(nn.Linear):
    """Linear layer that operates on the channel dimension."""
    def forward(self, x):
        if x.dim() == 2:
            return super().forward(x)
        # Handle multi-dimensional input
        axis_ref = len(x.shape) - 1
        x = torch.transpose(x, 1, axis_ref)
        out_shape = list(x.shape)
        out_shape[-1] = self.out_features
        x = x.reshape(-1, x.shape[-1])
        x = x.matmul(self.weight.t())
        if self.bias is not None:
            x = x + self.bias[None, :]
        x = torch.transpose(x.view(out_shape), axis_ref, 1)
        return x


class OpenClipDetector(nn.Module):
    """
    Synthetic Image Detector using open_clip features.
    
    Architecture:
    - Backbone: open_clip ViT-L-14 from CommonPool (frozen)
    - Uses next-to-last features (before projection layer)
    - Classifier: ChannelLinear(num_features, 1) -> logit
    - Output: positive logit = synthetic/fake
    
    This model detects DALL-E 3, Midjourney v5, Stable Diffusion, Firefly, etc.
    """
    
    def __init__(self):
        super().__init__()
        
        # Load open_clip ViT-L-14 CommonPool backbone
        print("Loading open_clip ViT-L-14 CommonPool backbone...")
        backbone = open_clip.create_model(
            'ViT-L-14',
            pretrained='laion/CLIP-ViT-L-14-CommonPool.XL-s13B-b90K'
        )
        
        # Use next-to-last features (before projection)
        self.num_features = backbone.visual.proj.shape[0]
        backbone.visual.proj = None
        
        # Store backbone in a list to avoid registering it as a submodule
        # (we don't want its params in state_dict)
        self.bb = [backbone]
        
        # Classifier
        self.fc = ChannelLinear(self.num_features, 1)
        nn.init.normal_(self.fc.weight.data, 0.0, 0.02)
        
        # Build preprocessing
        self.preprocess = Compose([
            Resize(224, interpolation=InterpolationMode.BICUBIC),
            CenterCrop((224, 224)),
            ToTensor(),
            Normalize(mean=CLIP_MEAN, std=CLIP_STD),
        ])
    
    def to(self, *args, **kwargs):
        self.bb[0].to(*args, **kwargs)
        return super().to(*args, **kwargs)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.bb[0].eval()
            features = self.bb[0].encode_image(x, normalize=True)
        return self.fc(features)

    @classmethod
    def load_pretrained(
        cls,
        weights_path: str,
        device: Optional[str] = None,
    ) -> 'OpenClipDetector':
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print("Loading OpenClip Synthetic Image Detector...")
        model = cls()
        
        if weights_path and Path(weights_path).exists():
            dat = torch.load(weights_path, map_location='cpu', weights_only=False)
            
            # Handle different weight formats
            if 'model' in dat:
                state = dat['model']
                # Remove 'module.' prefix if present
                if any(k.startswith('module.') for k in state):
                    state = {k[7:]: v for k, v in state.items()}
                model.load_state_dict(state, strict=False)
            elif 'state_dict' in dat:
                model.load_state_dict(dat['state_dict'], strict=False)
            else:
                # Direct state dict with fc weights only
                model.load_state_dict(dat, strict=False)
            
            print(f"Loaded weights from {weights_path}")
        else:
            print(f"WARNING: No weights at {weights_path}")
        
        model.to(device)
        model.eval()
        print(f"OpenClip Detector ready on {device}")
        return model


def create_clip_detector(
    weights_path: str,
    device: Optional[str] = None,
) -> OpenClipDetector:
    """Factory function."""
    return OpenClipDetector.load_pretrained(weights_path, device=device)
