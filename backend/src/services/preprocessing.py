"""
Preprocessing services for images and videos.
Handles loading, resizing, normalization, and frame extraction.
"""
import cv2
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional, Union, List, Tuple
import torchvision.transforms as transforms
from src.core.config import settings


class ImagePreprocessor:
    """
    Image preprocessing for deepfake detection models.

    Handles:
    - Loading images from various sources
    - Resizing to model input size
    - Normalization with ImageNet statistics
    - Conversion to tensors
    """

    def __init__(
        self,
        image_size: int = 224,
        mean: Optional[Tuple[float, float, float]] = None,
        std: Optional[Tuple[float, float, float]] = None
    ):
        """
        Initialize preprocessor.

        Args:
            image_size: Target size for images
            mean: Normalization mean (ImageNet default)
            std: Normalization std (ImageNet default)
        """
        self.image_size = image_size
        self.mean = mean or tuple(settings.IMAGENET_MEAN)
        self.std = std or tuple(settings.IMAGENET_STD)

        # Create transform pipeline
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.mean, std=self.std)
        ])

        # Transform without normalization (for visualization)
        self.transform_no_norm = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])

    def load_image(
        self,
        source: Union[str, Path, np.ndarray, Image.Image]
    ) -> Image.Image:
        """
        Load image from various sources.

        Args:
            source: Image path, numpy array, or PIL Image

        Returns:
            PIL Image in RGB format
        """
        if isinstance(source, (str, Path)):
            return Image.open(source).convert('RGB')
        elif isinstance(source, np.ndarray):
            if source.ndim == 2:
                # Grayscale
                source = cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
            elif source.shape[-1] == 4:
                # RGBA
                source = cv2.cvtColor(source, cv2.COLOR_RGBA2RGB)
            elif source.shape[-1] == 3 and source.dtype == np.uint8:
                # Assume BGR from OpenCV
                source = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
            return Image.fromarray(source)
        elif isinstance(source, Image.Image):
            return source.convert('RGB')
        else:
            raise TypeError(f"Unsupported image type: {type(source)}")

    def preprocess(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Preprocess image for model input.

        Args:
            image: Input image
            normalize: Whether to apply normalization

        Returns:
            Preprocessed tensor [3, H, W]
        """
        img = self.load_image(image)

        if normalize:
            return self.transform(img)
        else:
            return self.transform_no_norm(img)

    def preprocess_batch(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Preprocess a batch of images.

        Args:
            images: List of input images
            normalize: Whether to apply normalization

        Returns:
            Batch tensor [B, 3, H, W]
        """
        tensors = [self.preprocess(img, normalize) for img in images]
        return torch.stack(tensors)

    def denormalize(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Denormalize a tensor for visualization.

        Args:
            tensor: Normalized tensor

        Returns:
            Denormalized tensor with values in [0, 1]
        """
        mean = torch.tensor(self.mean).view(3, 1, 1)
        std = torch.tensor(self.std).view(3, 1, 1)

        if tensor.device != mean.device:
            mean = mean.to(tensor.device)
            std = std.to(tensor.device)

        denorm = tensor * std + mean
        return torch.clamp(denorm, 0, 1)

    def tensor_to_image(self, tensor: torch.Tensor) -> np.ndarray:
        """
        Convert tensor to numpy image for display.

        Args:
            tensor: Image tensor [3, H, W] or [B, 3, H, W]

        Returns:
            Numpy array [H, W, 3] with values in [0, 255]
        """
        if tensor.dim() == 4:
            tensor = tensor[0]

        # Denormalize if needed
        if tensor.min() < 0:
            tensor = self.denormalize(tensor)

        # Convert to numpy
        img = tensor.cpu().numpy()
        img = np.transpose(img, (1, 2, 0))
        img = (img * 255).astype(np.uint8)

        return img

    def resize(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        size: Optional[int] = None
    ) -> Image.Image:
        """
        Resize image.

        Args:
            image: Input image
            size: Target size (default: self.image_size)

        Returns:
            Resized PIL Image
        """
        size = size or self.image_size
        img = self.load_image(image)
        return img.resize((size, size), Image.BILINEAR)


class VideoPreprocessor:
    """
    Video preprocessing for deepfake detection.

    Handles:
    - Frame extraction from video files
    - Uniform frame sampling
    - Batch preprocessing of frames
    """

    def __init__(
        self,
        image_size: int = 224,
        n_frames: int = 32,
        mean: Optional[Tuple[float, float, float]] = None,
        std: Optional[Tuple[float, float, float]] = None
    ):
        """
        Initialize video preprocessor.

        Args:
            image_size: Target frame size
            n_frames: Number of frames to extract
            mean: Normalization mean
            std: Normalization std
        """
        self.image_size = image_size
        self.n_frames = n_frames
        self.image_preprocessor = ImagePreprocessor(image_size, mean, std)

    def extract_frames(
        self,
        video_path: Union[str, Path],
        n_frames: Optional[int] = None
    ) -> List[np.ndarray]:
        """
        Extract frames uniformly from video.

        Args:
            video_path: Path to video file
            n_frames: Number of frames (default: self.n_frames)

        Returns:
            List of frame arrays (RGB)
        """
        n_frames = n_frames or self.n_frames
        video_path = str(video_path)

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        # --- Cap decode resolution BEFORE reading any frames ---
        # cap.read() allocates the full-resolution frame in C++ memory internally.
        # Setting these properties tells the FFMPEG backend to decode at a smaller
        # resolution, so the internal buffer is never large.
        MAX_DECODE_SIZE = 640
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if orig_w > MAX_DECODE_SIZE or orig_h > MAX_DECODE_SIZE:
            scale = MAX_DECODE_SIZE / max(orig_w, orig_h)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(orig_w * scale))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(orig_h * scale))

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames == 0:
            cap.release()
            raise ValueError(f"Video has no frames: {video_path}")

        # Calculate frame indices for uniform sampling
        if total_frames <= n_frames:
            indices = list(range(total_frames))
        else:
            indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)

        frames = []
        for idx in indices:
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if ret and frame is not None:
                    # Resize to exact model input size
                    frame = cv2.resize(frame, (self.image_size, self.image_size),
                                       interpolation=cv2.INTER_AREA)
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames.append(frame)
            except cv2.error as e:
                print(f"Warning: skipping frame {idx}: {e}")
                continue

        cap.release()

        if not frames:
            raise ValueError("Could not extract any frames from the video.")

        # Pad with last frame if needed
        while len(frames) < n_frames:
            frames.append(frames[-1].copy())

        return frames[:n_frames]

    def preprocess_video(
        self,
        video_path: Union[str, Path],
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Extract and preprocess frames from video.

        Args:
            video_path: Path to video file
            normalize: Whether to apply normalization

        Returns:
            Tensor of frames [n_frames, 3, H, W]
        """
        frames = self.extract_frames(video_path)
        return self.image_preprocessor.preprocess_batch(frames, normalize)

    def get_video_info(self, video_path: Union[str, Path]) -> dict:
        """
        Get video information.

        Args:
            video_path: Path to video file

        Returns:
            Dictionary with video info
        """
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            return {'error': 'Could not open video'}

        info = {
            'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS)
        }

        cap.release()
        return info

    def extract_frame_at(
        self,
        video_path: Union[str, Path],
        frame_idx: int
    ) -> Optional[np.ndarray]:
        """
        Extract a specific frame from video.

        Args:
            video_path: Path to video file
            frame_idx: Frame index to extract

        Returns:
            Frame as numpy array (RGB) or None
        """
        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            return None

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()

        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None


def create_preprocessors(
    image_size: int = 380,
    n_frames: int = 32
) -> Tuple[ImagePreprocessor, VideoPreprocessor]:
    """
    Factory function to create preprocessors.

    Args:
        image_size: Target image size
        n_frames: Number of video frames

    Returns:
        (ImagePreprocessor, VideoPreprocessor)
    """
    image_preprocessor = ImagePreprocessor(image_size=image_size)
    video_preprocessor = VideoPreprocessor(image_size=image_size, n_frames=n_frames)

    return image_preprocessor, video_preprocessor
