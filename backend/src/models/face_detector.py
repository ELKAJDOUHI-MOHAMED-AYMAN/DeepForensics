"""
Face Detection module using MTCNN from facenet-pytorch.
Handles face detection, cropping, and alignment for deepfake analysis.
"""
import torch
import numpy as np
from PIL import Image
from typing import List, Optional, Tuple, Union
from facenet_pytorch import MTCNN
from pathlib import Path


class FaceDetector:
    """
    Face detection and extraction using MTCNN.

    MTCNN (Multi-task Cascaded Convolutional Networks) provides:
    - Fast and accurate face detection
    - Facial landmark detection (eyes, nose, mouth)
    - Face alignment capabilities
    """

    def __init__(
        self,
        image_size: int = 160,
        margin: int = 20,
        min_face_size: int = 20,
        thresholds: Tuple[float, float, float] = (0.6, 0.7, 0.7),
        device: Optional[str] = None
    ):
        """
        Initialize the face detector.

        Args:
            image_size: Output size for cropped faces
            margin: Margin to add around detected faces
            min_face_size: Minimum face size to detect
            thresholds: Detection thresholds for P-Net, R-Net, O-Net
            device: Device to run detection on ('cuda' or 'cpu')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        self.margin = margin

        # Initialize MTCNN
        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=list(thresholds),
            factor=0.709,
            post_process=True,
            device=self.device,
            keep_all=True  # Keep all detected faces
        )

        # Single face detector for when we only want one face
        self.mtcnn_single = MTCNN(
            image_size=image_size,
            margin=margin,
            min_face_size=min_face_size,
            thresholds=list(thresholds),
            factor=0.709,
            post_process=True,
            device=self.device,
            keep_all=False  # Return only the most confident face
        )

    def detect_faces(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        return_probs: bool = False
    ) -> Union[Optional[torch.Tensor], Tuple[Optional[torch.Tensor], Optional[np.ndarray]]]:
        """
        Detect all faces in an image.

        Args:
            image: Input image (path, PIL Image, or numpy array)
            return_probs: Whether to return detection probabilities

        Returns:
            face_tensors: Tensor of cropped faces [N, 3, H, W] or None
            probs: Detection probabilities (if return_probs=True)
        """
        # Load image if path provided
        img = self._load_image(image)

        # Detect faces
        faces, probs = self.mtcnn(img, return_prob=True)

        if faces is None:
            return (None, None) if return_probs else None

        # Ensure batch dimension
        if faces.dim() == 3:
            faces = faces.unsqueeze(0)
            probs = np.array([probs])

        if return_probs:
            return faces, probs
        return faces

    def detect_single_face(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        strategy: str = 'largest'
    ) -> Optional[torch.Tensor]:
        """
        Detect and return a single face from the image.

        Args:
            image: Input image
            strategy: Selection strategy ('largest', 'center', 'most_confident')

        Returns:
            face_tensor: Single face tensor [3, H, W] or None
        """
        img = self._load_image(image)

        if strategy == 'most_confident':
            # Use MTCNN with keep_all=False (returns most confident)
            face = self.mtcnn_single(img)
            return face

        # Get all faces with bounding boxes
        boxes, probs, landmarks = self.mtcnn.detect(img, landmarks=True)

        if boxes is None or len(boxes) == 0:
            return None

        # Select face based on strategy
        if strategy == 'largest':
            selected_idx = self._get_largest_face_idx(boxes)
        elif strategy == 'center':
            selected_idx = self._get_center_face_idx(boxes, img.size)
        else:
            selected_idx = 0

        # Extract the selected face
        face = self.mtcnn.extract(img, [boxes[selected_idx]], None)

        if face is not None and len(face) > 0:
            return face[0]
        return None

    def get_face_boxes(
        self,
        image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Get bounding boxes and landmarks for all faces.

        Args:
            image: Input image

        Returns:
            boxes: Bounding boxes [N, 4] (x1, y1, x2, y2)
            probs: Detection probabilities [N]
            landmarks: Facial landmarks [N, 5, 2]
        """
        img = self._load_image(image)
        boxes, probs, landmarks = self.mtcnn.detect(img, landmarks=True)
        return boxes, probs, landmarks

    def crop_face(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        box: np.ndarray,
        output_size: Optional[int] = None
    ) -> Image.Image:
        """
        Crop a face from the image given a bounding box.

        Args:
            image: Input image
            box: Bounding box [x1, y1, x2, y2]
            output_size: Size to resize cropped face to

        Returns:
            Cropped face as PIL Image
        """
        img = self._load_image(image)
        output_size = output_size or self.image_size

        # Add margin to box
        x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1
        margin_w = w * self.margin / 100
        margin_h = h * self.margin / 100

        x1 = max(0, x1 - margin_w)
        y1 = max(0, y1 - margin_h)
        x2 = min(img.width, x2 + margin_w)
        y2 = min(img.height, y2 + margin_h)

        # Crop and resize
        face = img.crop((x1, y1, x2, y2))
        face = face.resize((output_size, output_size), Image.BILINEAR)

        return face

    def extract_faces_for_detection(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        output_size: int = 380
    ) -> Tuple[Optional[torch.Tensor], int]:
        """
        Extract faces prepared for deepfake detection.

        Args:
            image: Input image
            output_size: Size for model input (380 for EfficientNet)

        Returns:
            faces: Tensor ready for model [N, 3, H, W]
            num_faces: Number of faces detected
        """
        img = self._load_image(image)
        boxes, probs, _ = self.mtcnn.detect(img, landmarks=True)

        if boxes is None or len(boxes) == 0:
            return None, 0

        faces = []
        for box in boxes:
            face = self.crop_face(img, box, output_size)
            # Convert to tensor and normalize
            face_tensor = torch.from_numpy(np.array(face)).float()
            face_tensor = face_tensor.permute(2, 0, 1) / 255.0
            faces.append(face_tensor)

        faces_tensor = torch.stack(faces)
        return faces_tensor, len(faces)

    def _load_image(
        self,
        image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Image.Image:
        """Load image from various input types."""
        if isinstance(image, (str, Path)):
            return Image.open(image).convert('RGB')
        elif isinstance(image, np.ndarray):
            return Image.fromarray(image).convert('RGB')
        elif isinstance(image, Image.Image):
            return image.convert('RGB')
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

    def _get_largest_face_idx(self, boxes: np.ndarray) -> int:
        """Get index of the largest face by area."""
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return int(np.argmax(areas))

    def _get_center_face_idx(
        self,
        boxes: np.ndarray,
        image_size: Tuple[int, int]
    ) -> int:
        """Get index of the face closest to image center."""
        img_center = np.array([image_size[0] / 2, image_size[1] / 2])
        face_centers = (boxes[:, :2] + boxes[:, 2:4]) / 2
        distances = np.linalg.norm(face_centers - img_center, axis=1)
        return int(np.argmin(distances))


# Convenience function for quick face detection
def detect_faces_quick(
    image_path: str,
    device: Optional[str] = None
) -> Tuple[Optional[torch.Tensor], int]:
    """
    Quick face detection from image path.

    Args:
        image_path: Path to image
        device: Device to use

    Returns:
        faces: Face tensors or None
        count: Number of faces
    """
    detector = FaceDetector(device=device)
    faces = detector.detect_faces(image_path)
    if faces is None:
        return None, 0
    return faces, len(faces)
