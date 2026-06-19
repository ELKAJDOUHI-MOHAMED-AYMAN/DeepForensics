"""
Deepfake Detection API v11 — Proxy to Colab GPU Backend.

All inference runs on Colab via Ngrok.  This server forwards the uploaded
file + mode to the Colab /predict endpoint' and relays the JSON back.

Colab /predict contract (Cell 13):
    Request :  POST  multipart/form-data
               - file : JPEG / PNG image
               - mode : "ensemble" | "custom"
    Response:  { label, confidence, model_type, heatmap }
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import httpx
import logging

# ── Config ────────────────────────────────────────────────────────────
# Default Colab Ngrok URL — can be changed at runtime via POST /config
COLAB_API_URL: str = "https://unulcerative-unexistentially-chandler.ngrok-free.dev"

CORS_ORIGINS = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
]

# httpx timeout — video processing can be very slow on Colab
TIMEOUT = httpx.Timeout(connect=20.0, read=300.0, write=120.0, pool=20.0)

# ── Logging ───────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
)
logger = logging.getLogger("deepfake-proxy")

# ── App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Deepfake Detection Proxy",
    version="11.0.0",
    description="Forwards media to the Colab GPU for deepfake analysis.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Extra headers needed so Ngrok free-tier doesn't serve its
# interstitial browser-warning HTML page instead of proxying to Colab.
NGROK_HEADERS = {
    "ngrok-skip-browser-warning": "true",
    "User-Agent": "DeepForensics-Proxy/11",
}


# ── Endpoints ─────────────────────────────────────────────────────────
@app.get("/")
async def root():
    return {
        "name": "Deepfake Detection Proxy",
        "version": "11.0.0",
        "colab_api": COLAB_API_URL,
    }


@app.get("/health")
async def health():
    """Check local proxy + whether the Colab tunnel is reachable."""
    colab_ok = False
    colab_detail = ""
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(f"{COLAB_API_URL}/health", headers=NGROK_HEADERS)
            colab_ok = r.status_code == 200
            colab_detail = r.text[:300]
    except Exception as exc:
        colab_detail = str(exc)
    return {
        "proxy": "healthy",
        "colab_url": COLAB_API_URL,
        "colab_reachable": colab_ok,
        "colab_detail": colab_detail,
    }


@app.post("/config")
async def update_config(colab_url: str = Form(...)):
    """Hot-swap the Colab Ngrok URL without restarting the server."""
    global COLAB_API_URL
    COLAB_API_URL = colab_url.rstrip("/")
    logger.info("🔧 COLAB_API_URL changed to %s", COLAB_API_URL)
    return {"colab_url": COLAB_API_URL}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    mode: str = Form("ensemble"),
):
    """
    Forward an image to the Colab /predict endpoint.

    - **file** : image (JPEG / PNG / WebP)
    - **mode** : "ensemble" (SOTA DeepfakeBench) or "custom" (MyModel MobileNetV2)

    Returns the Colab JSON verbatim:
        { label, confidence, model_type, heatmap }
    """
    if mode not in ("ensemble", "custom"):
        raise HTTPException(422, f"mode must be 'ensemble' or 'custom', got '{mode}'")

    contents = await file.read()
    content_type = file.content_type or "application/octet-stream"
    filename = file.filename or "upload"

    logger.info(
        "▶ /predict  mode=%s  file=%s  type=%s  bytes=%d",
        mode, filename, content_type, len(contents),
    )

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            resp = await client.post(
                f"{COLAB_API_URL}/predict",
                # Build multipart exactly as Colab expects:
                #   - "file"  → the binary image
                #   - "mode"  → text field ("ensemble" or "custom")
                files={"file": (filename, contents, content_type)},
                data={"mode": mode},
                headers=NGROK_HEADERS,
            )

        logger.info("◀ Colab  status=%d  bytes=%d", resp.status_code, len(resp.content))

        # If Ngrok returned its interstitial HTML page (200 but HTML body)
        ctype = resp.headers.get("content-type", "")
        if "text/html" in ctype:
            body_snippet = resp.text[:300]
            logger.error("◀ Ngrok returned HTML instead of JSON: %s", body_snippet)
            raise HTTPException(
                502,
                "Ngrok returned its browser-warning page instead of the Colab API. "
                "The tunnel may have expired. Please restart Cell 13 in Colab and "
                "update the Ngrok URL.",
            )

        resp.raise_for_status()
        result = resp.json()
        logger.info(
            "◀ Result  label=%s  confidence=%s  model_type=%s  heatmap=%s",
            result.get("label"),
            result.get("confidence"),
            result.get("model_type"),
            "yes" if result.get("heatmap") else "no",
        )
        # Log full body (truncate heatmap for readability)
        debug = {k: (v[:60] + "..." if isinstance(v, str) and len(v) > 60 else v) for k, v in result.items()}
        logger.info("◀ Full response: %s", debug)
        return result

    except HTTPException:
        raise  # re-raise our own exceptions
    except httpx.TimeoutException:
        logger.error("◀ Colab timed out")
        raise HTTPException(504, "Colab timed out. Is the notebook still running?")
    except httpx.HTTPStatusError as exc:
        body = exc.response.text[:500]
        logger.error("◀ Colab HTTP %d: %s", exc.response.status_code, body)
        # If it's HTML (Ngrok error page), give a clearer message
        if "text/html" in exc.response.headers.get("content-type", ""):
            raise HTTPException(502, "Ngrok tunnel error. Restart Cell 13 in Colab.")
        raise HTTPException(exc.response.status_code, body)
    except Exception as exc:
        logger.exception("◀ Unexpected proxy error")
        raise HTTPException(502, f"Proxy error: {exc}")


# ── Run ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)
