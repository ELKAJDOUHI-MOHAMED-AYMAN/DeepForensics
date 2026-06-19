"""
Dataset loaders for Deepfake Detection training.
Supports FaceForensics++, Celeb-DF, DFDC, and custom datasets.
"""
import os
import cv2
import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Optional, Tuple, List, Callable, Dict, Any
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms


class DeepfakeDataset(Dataset):
    """
    Dataset for deepfake detection from images.

    Supports multiple dataset formats:
    - FaceForensics++: videos organized by manipulation type
    - Celeb-DF: celebrity deepfakes
    - DFDC: Facebook's deepfake detection challenge
    - Custom: folder structure with 'real' and 'fake' subdirectories

    Expected folder structure for custom datasets:
    ```
    data_dir/
    ├── train/
    │   ├── real/
    │   │   ├── image1.jpg
    │   │   └── ...
    │   └── fake/
    │       ├── image1.jpg
    │       └── ...
    ├── val/
    │   ├── real/
    │   └── fake/
    └── test/
        ├── real/
        └── fake/
    ```
    """

    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        image_size: int = 380,
        max_samples: Optional[int] = None,
        balance_classes: bool = True
    ):
        """
        Initialize the dataset.

        Args:
            root_dir: Root directory containing the dataset
            split: Data split ('train', 'val', 'test')
            transform: Optional transform to apply to images
            image_size: Size to resize images to
            max_samples: Maximum number of samples per class (for debugging)
            balance_classes: Whether to balance real/fake samples
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size
        self.balance_classes = balance_classes

        # Setup transforms
        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transforms(split)

        # Load image paths and labels
        self.samples = self._load_samples(max_samples)

        print(f"Loaded {len(self.samples)} samples for {split} split")
        self._print_class_distribution()

    def _get_default_transforms(self, split: str) -> transforms.Compose:
        """Get default transforms based on split."""
        if split == 'train':
            return transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.1
                ),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            return transforms.Compose([
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def _load_samples(self, max_samples: Optional[int] = None) -> List[Tuple[str, int]]:
        """Load all image paths and labels."""
        samples = []

        # Try different directory structures
        split_dir = self.root_dir / self.split

        if not split_dir.exists():
            # Maybe root_dir is already the split directory
            split_dir = self.root_dir

        # Load real images (label = 0)
        real_dirs = [
            split_dir / 'real',
            split_dir / 'Real',
            split_dir / 'original',
            split_dir / 'Original',
        ]

        real_samples = []
        for real_dir in real_dirs:
            if real_dir.exists():
                real_samples.extend(self._load_from_directory(real_dir, label=0))
                break

        # Load fake images (label = 1)
        fake_dirs = [
            split_dir / 'fake',
            split_dir / 'Fake',
            split_dir / 'manipulated',
            split_dir / 'Manipulated',
        ]

        fake_samples = []
        for fake_dir in fake_dirs:
            if fake_dir.exists():
                fake_samples.extend(self._load_from_directory(fake_dir, label=1))
                break

        # Apply max samples limit
        if max_samples is not None:
            real_samples = real_samples[:max_samples]
            fake_samples = fake_samples[:max_samples]

        # Balance classes if requested
        if self.balance_classes:
            min_samples = min(len(real_samples), len(fake_samples))
            if min_samples > 0:
                real_samples = real_samples[:min_samples]
                fake_samples = fake_samples[:min_samples]

        samples = real_samples + fake_samples

        if len(samples) == 0:
            print(f"Warning: No samples found in {split_dir}")
            print(f"Expected structure: {split_dir}/real/ and {split_dir}/fake/")

        return samples

    def _load_from_directory(
        self,
        directory: Path,
        label: int
    ) -> List[Tuple[str, int]]:
        """Load all image files from a directory."""
        samples = []
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

        for file_path in directory.rglob('*'):
            if file_path.suffix.lower() in valid_extensions:
                samples.append((str(file_path), label))

        return samples

    def _print_class_distribution(self):
        """Print class distribution."""
        real_count = sum(1 for _, label in self.samples if label == 0)
        fake_count = sum(1 for _, label in self.samples if label == 1)
        print(f"  Real: {real_count}, Fake: {fake_count}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample.

        Args:
            idx: Sample index

        Returns:
            image: Transformed image tensor
            label: Class label (0=real, 1=fake)
        """
        image_path, label = self.samples[idx]

        # Load image
        image = Image.open(image_path).convert('RGB')

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        return image, label


class VideoFrameDataset(Dataset):
    """
    Dataset for deepfake detection from videos.
    Extracts frames from videos for analysis.
    """

    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        n_frames: int = 32,
        image_size: int = 380,
        max_videos: Optional[int] = None
    ):
        """
        Initialize video dataset.

        Args:
            root_dir: Root directory
            split: Data split
            transform: Optional transform
            n_frames: Number of frames to extract per video
            image_size: Size to resize frames to
            max_videos: Maximum number of videos (for debugging)
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.n_frames = n_frames
        self.image_size = image_size

        if transform is not None:
            self.transform = transform
        else:
            self.transform = self._get_default_transforms(split)

        # Load video paths
        self.videos = self._load_videos(max_videos)

        print(f"Loaded {len(self.videos)} videos for {split} split")

    def _get_default_transforms(self, split: str) -> transforms.Compose:
        """Get default transforms."""
        if split == 'train':
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.image_size, self.image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

    def _load_videos(self, max_videos: Optional[int] = None) -> List[Tuple[str, int]]:
        """Load video paths and labels."""
        videos = []
        split_dir = self.root_dir / self.split

        if not split_dir.exists():
            split_dir = self.root_dir

        valid_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

        # Load real videos
        for real_dir in [split_dir / 'real', split_dir / 'Real']:
            if real_dir.exists():
                for file_path in real_dir.rglob('*'):
                    if file_path.suffix.lower() in valid_extensions:
                        videos.append((str(file_path), 0))

        # Load fake videos
        for fake_dir in [split_dir / 'fake', split_dir / 'Fake']:
            if fake_dir.exists():
                for file_path in fake_dir.rglob('*'):
                    if file_path.suffix.lower() in valid_extensions:
                        videos.append((str(file_path), 1))

        if max_videos is not None:
            videos = videos[:max_videos]

        return videos

    def extract_frames(self, video_path: str) -> List[np.ndarray]:
        """Extract frames uniformly from video."""
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames == 0:
            cap.release()
            raise ValueError(f"Video has no frames: {video_path}")

        # Calculate frame indices
        if total_frames <= self.n_frames:
            indices = list(range(total_frames))
        else:
            indices = np.linspace(0, total_frames - 1, self.n_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                # Convert BGR to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)

        cap.release()

        # Pad if needed
        while len(frames) < self.n_frames:
            frames.append(frames[-1] if frames else np.zeros((224, 224, 3), dtype=np.uint8))

        return frames[:self.n_frames]

    def __len__(self) -> int:
        return len(self.videos)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get video frames.

        Returns:
            frames: Tensor [n_frames, 3, H, W]
            label: Class label
        """
        video_path, label = self.videos[idx]

        # Extract frames
        frames = self.extract_frames(video_path)

        # Apply transforms
        transformed_frames = []
        for frame in frames:
            if self.transform:
                frame = self.transform(frame)
            transformed_frames.append(frame)

        frames_tensor = torch.stack(transformed_frames)

        return frames_tensor, label


class FaceForensicsDataset(DeepfakeDataset):
    """
    Specialized dataset for FaceForensics++ dataset.

    FaceForensics++ structure:
    ```
    root_dir/
    ├── original_sequences/
    │   └── youtube/
    │       └── c23/  (or c40)
    │           └── videos/
    ├── manipulated_sequences/
    │   ├── Deepfakes/
    │   ├── Face2Face/
    │   ├── FaceSwap/
    │   └── NeuralTextures/
    ```
    """

    MANIPULATION_TYPES = [
        'Deepfakes',
        'Face2Face',
        'FaceSwap',
        'NeuralTextures'
    ]

    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        compression: str = 'c23',
        manipulation_types: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Initialize FaceForensics++ dataset.

        Args:
            root_dir: Root directory
            split: Data split
            compression: Compression level ('c23' or 'c40')
            manipulation_types: Which manipulations to include
            **kwargs: Additional arguments for parent class
        """
        self.compression = compression
        self.manipulation_types = manipulation_types or self.MANIPULATION_TYPES

        super().__init__(root_dir, split, **kwargs)

    def _load_samples(self, max_samples: Optional[int] = None) -> List[Tuple[str, int]]:
        """Load FaceForensics++ samples."""
        samples = []

        # Load split file if exists
        split_file = self.root_dir / 'splits' / f'{self.split}.json'

        # Load original (real) videos
        original_dir = self.root_dir / 'original_sequences' / 'youtube' / self.compression / 'videos'
        if original_dir.exists():
            real_samples = self._load_from_directory(original_dir, label=0)
            samples.extend(real_samples[:max_samples] if max_samples else real_samples)

        # Load manipulated (fake) videos
        for manip_type in self.manipulation_types:
            manip_dir = self.root_dir / 'manipulated_sequences' / manip_type / self.compression / 'videos'
            if manip_dir.exists():
                fake_samples = self._load_from_directory(manip_dir, label=1)
                samples.extend(fake_samples[:max_samples] if max_samples else fake_samples)

        return samples


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 380,
    max_samples: Optional[int] = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders.

    Args:
        data_dir: Root data directory
        batch_size: Batch size
        num_workers: Number of worker processes
        image_size: Image size
        max_samples: Max samples per class (for debugging)

    Returns:
        train_loader, val_loader, test_loader
    """
    train_dataset = DeepfakeDataset(
        root_dir=data_dir,
        split='train',
        image_size=image_size,
        max_samples=max_samples
    )

    val_dataset = DeepfakeDataset(
        root_dir=data_dir,
        split='val',
        image_size=image_size,
        max_samples=max_samples
    )

    test_dataset = DeepfakeDataset(
        root_dir=data_dir,
        split='test',
        image_size=image_size,
        max_samples=max_samples
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
