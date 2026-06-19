"""
Startup script for the Deepfake Detection API.

Usage:
    python run.py

Or directly with uvicorn:
    uvicorn src.main:app --reload --port 8000
"""
import uvicorn
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.core.config import settings


def main():
    """Run the FastAPI server."""
    print("=" * 60)
    print("  Deepfake Detection API")
    print("=" * 60)
    print(f"  Server: http://{settings.HOST}:{settings.PORT}")
    print(f"  Docs:   http://localhost:{settings.PORT}/docs")
    print(f"  Device: {settings.DEVICE}")
    print("=" * 60)
    print()

    uvicorn.run(
        "src.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )


if __name__ == "__main__":
    main()
