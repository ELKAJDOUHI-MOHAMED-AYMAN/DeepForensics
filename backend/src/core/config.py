"""
Configuration settings for the Deepfake Detection application.
"""
from pydantic_settings import BaseSettings
from pathlib import Path
from typing import List
import torch


class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # API Configuration
    API_V1_PREFIX: str = "/api/v1"
    API_TITLE: str = "Deepfake Detection API"
    API_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # CORS Configuration
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ]
    CORS_ALLOW_CREDENTIALS: bool = True
    CORS_ALLOW_METHODS: List[str] = ["*"]
    CORS_ALLOW_HEADERS: List[str] = ["*"]

    # File Upload Configuration
    UPLOAD_DIR: str = "src/uploads"
    MAX_IMAGE_SIZE: int = 50 * 1024 * 1024  # 50MB
    MAX_VIDEO_SIZE: int = 500 * 1024 * 1024  # 500MB
    ALLOWED_IMAGE_EXTENSIONS: List[str] = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    ALLOWED_VIDEO_EXTENSIONS: List[str] = [".mp4", ".avi", ".mov", ".mkv", ".webm"]

    # Model Configuration
    MODEL_DIR: str = "checkpoints"
    CNN_MODEL_PATH: str = "umm-maybe/AI-image-detector"
    FREQUENCY_MODEL_PATH: str = "checkpoints/frequency_detector.pth"
    FUSION_MODEL_PATH: str = "checkpoints/fusion_module.pth"

    # Detection Configuration
    CONFIDENCE_THRESHOLD: float = 0.5
    IMAGE_SIZE: int = 224  # CLIP ViT-L/14 input size
    FACE_MIN_SIZE: int = 20  # Minimum face size for detection
    VIDEO_SAMPLE_FRAMES: int = 32  # Number of frames to sample from video

    # Device Configuration
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    # CLIP normalization values (used by the CLIP-based detector)
    IMAGENET_MEAN: List[float] = [0.48145466, 0.4578275, 0.40821073]
    IMAGENET_STD: List[float] = [0.26862954, 0.26130258, 0.27577711]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

    def get_upload_path(self) -> Path:
        """Get the upload directory path, creating it if necessary."""
        path = Path(self.UPLOAD_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_model_path(self) -> Path:
        """Get the model directory path, creating it if necessary."""
        path = Path(self.MODEL_DIR)
        path.mkdir(parents=True, exist_ok=True)
        return path


# Global settings instance
settings = Settings()
