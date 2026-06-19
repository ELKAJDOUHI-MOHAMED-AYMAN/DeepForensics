"""
HuggingFace-based Universal AI Image Detector.

Uses a lightweight Vision Transformer (ViT-Base) model from HuggingFace
trained explicitly to detect Midjourney, Stable Diffusion, DALL-E, etc.
These models understand both photorealistic and artistic AI artifacts.
"""
import torch
import torch.nn as nn
from transformers import pipeline
from PIL import Image
from typing import Optional, Union, Dict


class HuggingFaceFakeDetector:
    """
    Fake Image Detector using HuggingFace Transformers.
    
    Default Model: `umm-maybe/AI-image-detector`
    - Returns labels: "artificial" or "human"
    
    This avoids the MemoryError of 1.7GB CLIP models as it uses a 
    standard ViT-Base model (~340MB) which loads instantly.
    """

    def __init__(self, model_name: str = "umm-maybe/AI-image-detector", device: str = "cpu"):
        print(f"Loading HuggingFace Fake Detector ({model_name}) on {device}...")
        
        # Specify device: -1 for CPU, 0 for first GPU
        device_id = 0 if device == "cuda" and torch.cuda.is_available() else -1
        
        # Load the pipeline
        # The pipeline handles its own preprocessing (resizing, normalization)
        self.pipe = pipeline("image-classification", model=model_name, device=device_id)
        
        print("HuggingFace Fake Detector ready.")

    def predict(self, image: Image.Image) -> float:
        """
        Predict the probability that an image is fake/AI-generated.
        
        Args:
            image: PIL Image object
            
        Returns:
            Probability of being fake [0.0, 1.0]
        """
        # The pipeline returns a list of dicts: [{'label': 'artificial', 'score': 0.99}, ...]
        results = self.pipe(image)
        
        # Find the 'artificial' or 'fake' label score
        fake_prob = 0.0
        
        for res in results:
            label = res['label'].lower()
            if 'artificial' in label or 'fake' in label or 'ai' in label:
                fake_prob = res['score']
                break
                
        # If the model uses real/human and we didn't find the fake label, deduce it
        if fake_prob == 0.0:
            for res in results:
                label = res['label'].lower()
                if 'human' in label or 'real' in label or 'authentic' in label:
                    fake_prob = 1.0 - res['score']
                    break
                    
        return fake_prob

    @classmethod
    def load_pretrained(
        cls,
        model_name: str = "umm-maybe/AI-image-detector",
        device: Optional[str] = None,
    ) -> 'HuggingFaceFakeDetector':
        
        device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        return cls(model_name=model_name, device=device)


def create_hf_detector(
    model_name: str = "umm-maybe/AI-image-detector",
    device: Optional[str] = None,
) -> HuggingFaceFakeDetector:
    """Factory function."""
    return HuggingFaceFakeDetector.load_pretrained(model_name, device=device)
