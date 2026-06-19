"""
Upload service for handling file uploads.
"""
import uuid
import aiofiles
from pathlib import Path
from typing import Tuple
from fastapi import UploadFile

from src.core.config import settings


class UploadService:
    """Service for handling file uploads."""

    def __init__(self):
        self.upload_dir = settings.get_upload_path()

    def validate_image(self, file: UploadFile) -> Tuple[bool, str]:
        """
        Validate an image file.

        Returns:
            (is_valid, error_message)
        """
        if not file.filename:
            return False, "No filename provided"

        ext = Path(file.filename).suffix.lower()
        if ext not in settings.ALLOWED_IMAGE_EXTENSIONS:
            return False, f"Invalid image format. Allowed: {', '.join(settings.ALLOWED_IMAGE_EXTENSIONS)}"

        return True, ""

    def validate_video(self, file: UploadFile) -> Tuple[bool, str]:
        """
        Validate a video file.

        Returns:
            (is_valid, error_message)
        """
        if not file.filename:
            return False, "No filename provided"

        ext = Path(file.filename).suffix.lower()
        if ext not in settings.ALLOWED_VIDEO_EXTENSIONS:
            return False, f"Invalid video format. Allowed: {', '.join(settings.ALLOWED_VIDEO_EXTENSIONS)}"

        return True, ""

    async def save_file(
        self,
        file: UploadFile,
        file_type: str
    ) -> Tuple[str, str, int]:
        """
        Save uploaded file to disk.

        Args:
            file: Uploaded file
            file_type: 'image' or 'video'

        Returns:
            (file_id, file_path, file_size)
        """
        # Generate unique file ID
        file_id = str(uuid.uuid4())

        # Get file extension
        ext = Path(file.filename).suffix.lower()

        # Create file path
        file_path = self.upload_dir / f"{file_id}{ext}"

        # Save file
        file_size = 0
        async with aiofiles.open(file_path, 'wb') as f:
            while True:
                chunk = await file.read(1024 * 1024)  # 1MB chunks
                if not chunk:
                    break
                await f.write(chunk)
                file_size += len(chunk)

        return file_id, str(file_path), file_size

    def get_file_path(self, file_id: str) -> Path:
        """Get the path for a file ID."""
        # Search for file with any extension
        for file in self.upload_dir.glob(f"{file_id}.*"):
            return file
        return None

    def delete_file(self, file_id: str) -> bool:
        """Delete a file by ID."""
        file_path = self.get_file_path(file_id)
        if file_path and file_path.exists():
            file_path.unlink()
            return True
        return False


# Global service instance
upload_service = UploadService()
