"""
Pydantic schemas for upload endpoints.
"""
from pydantic import BaseModel
from typing import Optional


class UploadResponse(BaseModel):
    """Response for file upload."""
    status: str
    file_id: str
    filename: str
    file_type: str  # 'image' or 'video'
    file_size: int  # in bytes

    class Config:
        json_schema_extra = {
            "example": {
                "status": "success",
                "file_id": "abc123-def456",
                "filename": "test_image.jpg",
                "file_type": "image",
                "file_size": 1024000
            }
        }


class UploadError(BaseModel):
    """Error response for upload failures."""
    status: str = "error"
    message: str
    detail: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "status": "error",
                "message": "File too large",
                "detail": "Maximum file size is 50MB for images"
            }
        }
