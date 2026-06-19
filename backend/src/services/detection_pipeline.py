"""
Complete Detection Pipeline for Deepfake Detection.
Uses CLIP-based Universal Fake Image Detector (Ojha et al., CVPR 2023) for accurate detection.
"""
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional, Union, Dict, Any, List, Tuple
from dataclasses import dataclass, asdict
import time
import base64
from io import BytesIO

from src.core.config import settings
from src.models.face_detector import FaceDetector
from src.models.hf_detector import HuggingFaceFakeDetector, create_hf_detector
from src.services.preprocessing import ImagePreprocessor, VideoPreprocessor


@dataclass
class DetectionResult:
    """Result of deepfake detection on a single image."""
    is_deepfake: bool
    confidence: float
    cnn_score: float
    frequency_score: float
    fusion_score: float
    heatmap_base64: Optional[str] = None
    num_faces: int = 0
    processing_time_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FrameResult:
    """Result for a single video frame."""
    frame_idx: int
    is_deepfake: bool
    confidence: float
    cnn_score: float
    frequency_score: float


@dataclass
class VideoDetectionResult:
    """Result of deepfake detection on a video."""
    is_deepfake: bool
    confidence: float
    cnn_score: float
    frequency_score: float
    frame_results: List[FrameResult]
    total_frames_analyzed: int
    most_suspicious_frame: int
    processing_time_ms: int = 0

    def to_dict(self) -> Dict[str, Any]:
        result = asdict(self)
        result['frame_results'] = [asdict(f) for f in self.frame_results]
        return result


class DeepfakeDetector:
    """
    Complete deepfake detection pipeline.

    Combines:
    - Face detection (MTCNN)
    - CNN-based detection (EfficientNet-B4)
    - Frequency analysis (DCT + CNN)
    - Prediction fusion
    - Visual explanation (GradCAM)
    """

    _instance: Optional['DeepfakeDetector'] = None

    def __init__(
        self,
        device: Optional[str] = None,
        cnn_checkpoint: Optional[str] = None,
        freq_checkpoint: Optional[str] = None,
        fusion_checkpoint: Optional[str] = None,
        use_face_detection: bool = True,
        use_frequency: bool = True,
        use_heatmap: bool = True
    ):
        """
        Initialize the detector.

        Args:
            device: Device to use ('cuda' or 'cpu')
            cnn_checkpoint: Path to CNN model checkpoint
            freq_checkpoint: Path to frequency model checkpoint (unused with DFDC)
            fusion_checkpoint: Path to fusion module checkpoint (unused with DFDC)
            use_face_detection: Whether to detect and crop faces
            use_frequency: Whether to use frequency analysis (unused with DFDC)
            use_heatmap: Whether to generate heatmaps (not supported with DFDC model)
        """
        self.device = device or settings.DEVICE
        self.use_face_detection = use_face_detection
        self.use_frequency = False  # CLIP model handles everything
        self.use_heatmap = False  # Heatmap not supported with CLIP model

        print(f"Initializing DeepfakeDetector on {self.device}")

        # Initialize preprocessors
        self.image_preprocessor = ImagePreprocessor(image_size=settings.IMAGE_SIZE)
        self.video_preprocessor = VideoPreprocessor(
            image_size=settings.IMAGE_SIZE,
            n_frames=settings.VIDEO_SAMPLE_FRAMES
        )

        # Initialize face detector
        if use_face_detection:
            self.face_detector = FaceDetector(
                image_size=160,
                min_face_size=settings.FACE_MIN_SIZE,
                device=self.device
            )
        else:
            self.face_detector = None

        # Initialize HuggingFace-based universal fake detector
        self.cnn_model = create_hf_detector(
            model_name=cnn_checkpoint or settings.CNN_MODEL_PATH,
            device=self.device
        )

        # These are not used with HF model but kept for API compatibility
        self.dct_extractor = None
        self.freq_model = None
        self.fusion_module = None
        self.explainer = None

        print("DeepfakeDetector initialized successfully with HuggingFace Universal Detector")

    def _sigmoid_to_score(self, logit: float) -> float:
        """Convert single logit to fake probability using sigmoid."""
        import math
        return 1.0 / (1.0 + math.exp(-logit))

    @classmethod
    def get_instance(cls, **kwargs) -> 'DeepfakeDetector':
        """Get singleton instance of detector."""
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance

    @classmethod
    def reset_instance(cls):
        """Reset singleton instance."""
        cls._instance = None

    def detect_image(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        generate_heatmap: bool = True
    ) -> DetectionResult:
        """
        Detect deepfake in a single image.

        Args:
            image: Input image (path or data)
            generate_heatmap: Whether to generate visualization

        Returns:
            DetectionResult with scores and optional heatmap
        """
        start_time = time.time()

        # Load and preprocess image
        pil_image = self.image_preprocessor.load_image(image)
        image_tensor = self.image_preprocessor.preprocess(pil_image)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        # Face detection (for reporting only - HF uses full image)
        num_faces = 0
        if self.face_detector is not None:
            try:
                _, num_faces = self.face_detector.extract_faces_for_detection(
                    pil_image, output_size=settings.IMAGE_SIZE
                )
            except Exception as e:
                print(f"Face detection failed: {e}")
                num_faces = 0

        # HF model prediction -> expects PIL image directly
        fake_prob = self.cnn_model.predict(pil_image)
        cnn_score = fake_prob

        # No frequency analysis with HF model
        freq_score = fake_prob
        fusion_score = fake_prob

        # Determine final prediction
        is_deepfake = fusion_score > settings.CONFIDENCE_THRESHOLD
        confidence = fusion_score if is_deepfake else (1 - fusion_score)

        # Calculate processing time
        processing_time_ms = int((time.time() - start_time) * 1000)

        return DetectionResult(
            is_deepfake=is_deepfake,
            confidence=confidence,
            cnn_score=cnn_score,
            frequency_score=freq_score,
            fusion_score=fusion_score,
            heatmap_base64=None,
            num_faces=num_faces,
            processing_time_ms=processing_time_ms
        )

    def detect_video(
        self,
        video_path: Union[str, Path],
        n_frames: Optional[int] = None
    ) -> VideoDetectionResult:
        """
        Detect deepfake in a video by analyzing multiple frames.

        Args:
            video_path: Path to video file
            n_frames: Number of frames to analyze

        Returns:
            VideoDetectionResult with frame-level and overall scores
        """
        start_time = time.time()
        n_frames = n_frames or settings.VIDEO_SAMPLE_FRAMES

        # Extract frames
        frames = self.video_preprocessor.extract_frames(video_path, n_frames)

        # Analyze each frame
        frame_results = []
        cnn_scores = []
        freq_scores = []

        for idx, frame in enumerate(frames):
            
            # Convert numpy frame (RGB) to PIL Image for HF pipeline
            if isinstance(frame, np.ndarray):
                pil_frame = Image.fromarray(frame)
            else:
                pil_frame = frame

            # HF model prediction
            fake_prob = self.cnn_model.predict(pil_frame)
            cnn_score = fake_prob

            freq_score = fake_prob
            frame_score = fake_prob

            is_frame_fake = frame_score > settings.CONFIDENCE_THRESHOLD
            confidence = frame_score if is_frame_fake else (1 - frame_score)

            frame_results.append(FrameResult(
                frame_idx=idx,
                is_deepfake=is_frame_fake,
                confidence=confidence,
                cnn_score=cnn_score,
                frequency_score=freq_score
            ))

            cnn_scores.append(cnn_score)
            freq_scores.append(freq_score)

        # Aggregate results
        avg_cnn = np.mean(cnn_scores)
        avg_freq = np.mean(freq_scores)
        avg_fusion = avg_cnn

        is_deepfake = avg_fusion > settings.CONFIDENCE_THRESHOLD
        confidence = avg_fusion if is_deepfake else (1 - avg_fusion)

        # Find most suspicious frame
        most_suspicious = int(np.argmax(cnn_scores))

        processing_time_ms = int((time.time() - start_time) * 1000)

        return VideoDetectionResult(
            is_deepfake=is_deepfake,
            confidence=confidence,
            cnn_score=avg_cnn,
            frequency_score=avg_freq,
            frame_results=frame_results,
            total_frames_analyzed=len(frames),
            most_suspicious_frame=most_suspicious,
            processing_time_ms=processing_time_ms
        )

    def get_heatmap(
        self,
        image: Union[str, Path, np.ndarray, Image.Image]
    ) -> Optional[str]:
        """
        Generate heatmap for an image.

        Args:
            image: Input image

        Returns:
            Base64 encoded heatmap image or None
        """
        if not self.use_heatmap or self.explainer is None:
            return None

        pil_image = self.image_preprocessor.load_image(image)
        image_tensor = self.image_preprocessor.preprocess(pil_image)
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        try:
            base64_img, _ = self.explainer.explain_to_base64(
                image_tensor,
                original_image=pil_image
            )
            return base64_img
        except Exception as e:
            print(f"Heatmap generation failed: {e}")
            return None


def get_detector(**kwargs) -> DeepfakeDetector:
    """Get the singleton detector instance."""
    return DeepfakeDetector.get_instance(**kwargs)
