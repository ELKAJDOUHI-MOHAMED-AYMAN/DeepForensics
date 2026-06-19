"""
Upload endpoints for images and videos.
"""
from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path

from src.core.config import settings
from src.api.v1.upload.schemas import UploadResponse, UploadError
from src.api.v1.upload.service import upload_service

router = APIRouter(prefix="/upload", tags=["upload"])


@router.post(
    "/image",
    response_model=UploadResponse,
    responses={400: {"model": UploadError}, 413: {"model": UploadError}}
)
async def upload_image(file: UploadFile = File(...)):
    """
    Upload an image file for deepfake analysis.

    Supported formats: JPG, JPEG, PNG, BMP, WebP
    Maximum size: 50MB
    """
    # Validate file type
    is_valid, error_msg = upload_service.validate_image(file)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)

    # Check file size by reading
    file.file.seek(0, 2)  # Seek to end
    file_size = file.file.tell()
    file.file.seek(0)  # Reset to beginning

    if file_size > settings.MAX_IMAGE_SIZE:
        max_mb = settings.MAX_IMAGE_SIZE / (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {max_mb:.0f}MB"
        )

    # Save file
    try:
        file_id, file_path, saved_size = await upload_service.save_file(file, "image")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    return UploadResponse(
        status="success",
        file_id=file_id,
        filename=file.filename,
        file_type="image",
        file_size=saved_size
    )


@router.post(
    "/video",
    response_model=UploadResponse,
    responses={400: {"model": UploadError}, 413: {"model": UploadError}}
)
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video file for deepfake analysis.

    Supported formats: MP4, AVI, MOV, MKV, WebM
    Maximum size: 500MB
    """
    # Validate file type
    is_valid, error_msg = upload_service.validate_video(file)
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)

    # Check file size
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)

    if file_size > settings.MAX_VIDEO_SIZE:
        max_mb = settings.MAX_VIDEO_SIZE / (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size is {max_mb:.0f}MB"
        )

    # Save file
    try:
        file_id, file_path, saved_size = await upload_service.save_file(file, "video")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")

    return UploadResponse(
        status="success",
        file_id=file_id,
        filename=file.filename,
        file_type="video",
        file_size=saved_size
    )


@router.delete("/{file_id}")
async def delete_file(file_id: str):
    """Delete an uploaded file."""
    if upload_service.delete_file(file_id):
        return {"status": "success", "message": "File deleted"}
    raise HTTPException(status_code=404, detail="File not found")
