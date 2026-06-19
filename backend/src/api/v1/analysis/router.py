"""
Analysis endpoints for deepfake detection.
"""
from fastapi import APIRouter, HTTPException, Depends, Query
from typing import Optional
import asyncio

from src.api.v1.analysis.schemas import AnalysisResponse, VideoAnalysisResponse, AnalysisError, FrameResult
from src.api.v1.upload.service import upload_service
from src.services.detection_pipeline import DeepfakeDetector, get_detector
from src.core.config import settings

router = APIRouter(prefix="/analyze", tags=["analysis"])

# Global detector instance (lazy loaded)
_detector: Optional[DeepfakeDetector] = None


def get_detector_instance() -> DeepfakeDetector:
    """Get or create the detector instance."""
    global _detector
    if _detector is None:
        _detector = DeepfakeDetector(
            cnn_checkpoint=settings.CNN_MODEL_PATH,
            freq_checkpoint=settings.FREQUENCY_MODEL_PATH,
            fusion_checkpoint=settings.FUSION_MODEL_PATH,
            use_face_detection=True,
            use_frequency=True,
            use_heatmap=True
        )
    return _detector


@router.post(
    "/image/{file_id}",
    response_model=AnalysisResponse,
    responses={404: {"model": AnalysisError}, 500: {"model": AnalysisError}}
)
async def analyze_image(
    file_id: str,
    generate_heatmap: bool = Query(True, description="Generate visualization heatmap"),
    detector: DeepfakeDetector = Depends(get_detector_instance)
):
    """
    Analyze an uploaded image for deepfake content.

    Returns:
    - Detection verdict (real/fake)
    - Confidence scores from CNN and frequency analysis
    - Optional heatmap visualization
    """
    # Find the file
    file_path = upload_service.get_file_path(file_id)
    if file_path is None:
        raise HTTPException(status_code=404, detail="File not found")

    # Run detection in thread pool to avoid blocking
    try:
        result = await asyncio.to_thread(
            detector.detect_image,
            str(file_path),
            generate_heatmap
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}"
        )

    return AnalysisResponse(
        file_id=file_id,
        is_deepfake=result.is_deepfake,
        confidence=result.confidence,
        cnn_score=result.cnn_score,
        frequency_score=result.frequency_score,
        fusion_score=result.fusion_score,
        heatmap=result.heatmap_base64,
        num_faces=result.num_faces,
        processing_time_ms=result.processing_time_ms
    )


@router.post(
    "/video/{file_id}",
    response_model=VideoAnalysisResponse,
    responses={404: {"model": AnalysisError}, 500: {"model": AnalysisError}}
)
async def analyze_video(
    file_id: str,
    n_frames: int = Query(32, ge=1, le=64, description="Number of frames to analyze"),
    detector: DeepfakeDetector = Depends(get_detector_instance)
):
    """
    Analyze an uploaded video for deepfake content.

    Extracts frames uniformly and analyzes each for manipulation.

    Returns:
    - Overall detection verdict
    - Per-frame analysis results
    - Most suspicious frame index
    """
    # Find the file
    file_path = upload_service.get_file_path(file_id)
    if file_path is None:
        raise HTTPException(status_code=404, detail="File not found")

    # Run detection in thread pool
    try:
        result = await asyncio.to_thread(
            detector.detect_video,
            str(file_path),
            n_frames
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Video analysis failed: {str(e)}"
        )

    # Convert frame results to schema format
    frame_results = [
        FrameResult(
            frame_idx=fr.frame_idx,
            is_deepfake=fr.is_deepfake,
            confidence=fr.confidence,
            cnn_score=fr.cnn_score,
            frequency_score=fr.frequency_score
        )
        for fr in result.frame_results
    ]

    return VideoAnalysisResponse(
        file_id=file_id,
        is_deepfake=result.is_deepfake,
        confidence=result.confidence,
        cnn_score=result.cnn_score,
        frequency_score=result.frequency_score,
        frame_results=frame_results,
        total_frames_analyzed=result.total_frames_analyzed,
        most_suspicious_frame=result.most_suspicious_frame,
        processing_time_ms=result.processing_time_ms
    )


@router.get("/heatmap/{file_id}")
async def get_heatmap(
    file_id: str,
    detector: DeepfakeDetector = Depends(get_detector_instance)
):
    """
    Generate only the heatmap visualization for an image.

    Useful for getting visualization without full re-analysis.
    """
    file_path = upload_service.get_file_path(file_id)
    if file_path is None:
        raise HTTPException(status_code=404, detail="File not found")

    try:
        heatmap = await asyncio.to_thread(
            detector.get_heatmap,
            str(file_path)
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Heatmap generation failed: {str(e)}"
        )

    if heatmap is None:
        raise HTTPException(
            status_code=500,
            detail="Heatmap generation not available"
        )

    return {"file_id": file_id, "heatmap": heatmap}
