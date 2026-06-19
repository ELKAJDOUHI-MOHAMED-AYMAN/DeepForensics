"""
Pydantic schemas for analysis endpoints.
"""
from pydantic import BaseModel
from typing import Optional, List


class FrameResult(BaseModel):
    """Result for a single video frame."""
    frame_idx: int
    is_deepfake: bool
    confidence: float
    cnn_score: float
    frequency_score: float


class AnalysisResponse(BaseModel):
    """Response for image analysis."""
    file_id: str
    is_deepfake: bool
    confidence: float
    cnn_score: float
    frequency_score: float
    fusion_score: float
    heatmap: Optional[str] = None  # Base64 encoded image
    num_faces: int = 0
    processing_time_ms: int

    class Config:
        json_schema_extra = {
            "example": {
                "file_id": "abc123-def456",
                "is_deepfake": True,
                "confidence": 0.92,
                "cnn_score": 0.95,
                "frequency_score": 0.88,
                "fusion_score": 0.92,
                "heatmap": "data:image/png;base64,...",
                "num_faces": 1,
                "processing_time_ms": 245
            }
        }


class VideoAnalysisResponse(BaseModel):
    """Response for video analysis."""
    file_id: str
    is_deepfake: bool
    confidence: float
    cnn_score: float
    frequency_score: float
    frame_results: List[FrameResult]
    total_frames_analyzed: int
    most_suspicious_frame: int
    processing_time_ms: int

    class Config:
        json_schema_extra = {
            "example": {
                "file_id": "abc123-def456",
                "is_deepfake": True,
                "confidence": 0.89,
                "cnn_score": 0.91,
                "frequency_score": 0.85,
                "frame_results": [
                    {
                        "frame_idx": 0,
                        "is_deepfake": True,
                        "confidence": 0.88,
                        "cnn_score": 0.90,
                        "frequency_score": 0.84
                    }
                ],
                "total_frames_analyzed": 32,
                "most_suspicious_frame": 15,
                "processing_time_ms": 3500
            }
        }


class AnalysisError(BaseModel):
    """Error response for analysis failures."""
    status: str = "error"
    message: str
    detail: Optional[str] = None
