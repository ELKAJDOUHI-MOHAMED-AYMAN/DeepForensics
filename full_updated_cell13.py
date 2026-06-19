# ══════════════════════════════════════════════════════════════════════
# CELL 13 — Unified FastAPI Server (POST /predict) + Ngrok tunnel
# Depends on: Cell 4, Cell 6 (Video Models), and Cell 12 (custom_model)
# ★ SUPPORTS BOTH IMAGE AND VIDEO uploads with identical Cell 5 / Cell 6 logic
# ══════════════════════════════════════════════════════════════════════

# 🔧 CONFIGURATION — edit these two lines before running ──────────────
NGROK_TOKEN = "3BRxHEfknGQz3sKTBuyOeBAmQxI_7B5chrGkQVjNqjtA5e1NM"
API_PORT    = 8000
# ─────────────────────────────────────────────────────────────────────

import io, importlib, os, torch, cv2, base64, threading, traceback
import numpy as np
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pyngrok import ngrok

# ── Guard: ensure globals are present ──────────────────────────
try:
    _ = DEVICE
    _ = extract_face
    _ = preprocess
    _ = MODEL_REGISTRY
    _ = WEIGHTS_DIR
    _ = load_dfbench_model
    _ = predict_dfbench
    _ = free_model
    _ = get_score
    _ = load_hf_pipeline
    _ = predict_univfd
except NameError as _err:
    raise RuntimeError("Cell 4 globals missing. Run Cells 3 -> 4 first, then re-run this cell.") from _err

# ── Base64 Encoder ──────────────────────────────────────────────
def _ndarray_to_base64_png(rgb_array: np.ndarray) -> str:
    buf = io.IOBytes() if hasattr(io, 'IOBytes') else io.BytesIO()
    if rgb_array.max() <= 1.0:
        rgb_array = (rgb_array * 255).astype(np.uint8)
    Image.fromarray(rgb_array).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


# ═══════════════════════════════════════════════════════════════════════
# IMAGE LOGIC (From Cell 5)
# ═══════════════════════════════════════════════════════════════════════

def run_model_on_image(cfg, face_tensor, img_pil):
    if cfg.get('_skip'): return None
    score = None
    try:
        if cfg['type'] == 'dfbench':
            module_path, cls_name = cfg['cls'].rsplit('.', 1)
            mod = importlib.import_module(module_path)
            klass = getattr(mod, cls_name)
            model = load_dfbench_model(klass, cfg['yaml'], cfg['weights'])
            score = predict_dfbench(model, face_tensor)
            free_model(model)
        elif cfg['type'] == 'hf':
            pipe = load_hf_pipeline(cfg['task'], cfg['model_id'])
            r = pipe(img_pil)
            score = get_score(r, cfg['fake_labels'])
            free_model(pipe)
        elif cfg['type'] == 'univfd':
            score = predict_univfd(img_pil)
    except Exception as e: print(f"Error {cfg['name']}: {e}")
    return score

def generate_heatmap(face_tensor, face_rgb):
    path = f'{WEIGHTS_DIR}/xception_best.pth'
    if not os.path.exists(path): return None
    try:
        mod = importlib.import_module('detectors.xception_detector')
        xcep = load_dfbench_model(getattr(mod, 'XceptionDetector'), '/content/DeepfakeBench/training/config/detector/xception.yaml', path)
        inner = xcep.model if hasattr(xcep, 'model') else (xcep.backbone if hasattr(xcep, 'backbone') else xcep)
        class CamWrapper(torch.nn.Module):
            def __init__(self, m): super().__init__(); self.m = m
            def forward(self, x):
                res = self.m({'image': x, 'label': torch.zeros(x.shape[0]).long().to(DEVICE)}, inference=True)
                return res['cls'] if isinstance(res, dict) else res
        wrapped = CamWrapper(xcep)
        target = [inner.block12.rep[-1]]
        cam = GradCAM(model=wrapped, target_layers=target)
        mask = cam(input_tensor=face_tensor)[0, :]
        vis = show_cam_on_image(face_rgb.astype(np.float32)/255.0, mask, use_rgb=True)
        free_model(xcep)
        return vis
    except Exception as e: 
        return None

def execute_image_ensemble(image_data):
    img_pil = Image.open(io.BytesIO(image_data)).convert('RGB')
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    face_rgb, face_found = extract_face(img_bgr)
    face_tensor = preprocess(face_rgb) if face_found else preprocess(np.array(img_pil))

    active_models = [c for c in MODEL_REGISTRY if not c.get('_skip') and c.get('media', 'both') in ('both', 'image')]
    scores = {}

    for cfg in active_models:
        s = run_model_on_image(cfg, face_tensor, img_pil)
        scores[cfg['name']] = s

    valid = {k: v for k, v in scores.items() if v is not None}
    if not valid: return {"label": "REAL", "confidence": 0.5, "model_type": "SOTA Ensemble (DeepfakeBench)"}

    def _score(frag):
        for k, v in valid.items():
            if frag.lower() in k.lower(): return v
        return 0

    siglip_s = _score('siglip')
    siglip_real_anchor = siglip_s < 0.15

    cat1_f = [n for n in valid if 'cat 1' in next(c['cat'].lower() for c in active_models if c['name']==n) and valid[n] > 0.5]
    cat2_f = [n for n in valid if 'cat 2' in next(c['cat'].lower() for c in active_models if c['name']==n) and valid[n] > 0.5]
    cat3_f = [n for n in valid if 'cat 3' in next(c['cat'].lower() for c in active_models if c['name']==n) and valid[n] > 0.5]

    verdict, fake_type = 'REAL', 'None detected'

    if face_found:
        if siglip_s > 0.5: verdict, fake_type = 'FAKE', 'AI Generated Portrait (SD/MJ/DALL-E)'
        elif len(cat1_f) >= 2 and not siglip_real_anchor: verdict, fake_type = 'FAKE', 'FaceSwap / Face Reenactment'
        elif len(cat2_f + cat3_f) >= 2 and not siglip_real_anchor: verdict, fake_type = 'FAKE', 'AI Generated — GAN or Diffusion'
    else:
        if len(cat2_f + cat3_f) >= 2 or _score('haywood') > 0.75: verdict, fake_type = 'FAKE', 'AI Generated Image (No Face)'

    heatmap_b64 = None
    if face_found:
        hm = generate_heatmap(face_tensor, face_rgb)
        if hm is not None: heatmap_b64 = _ndarray_to_base64_png(hm)

    avg_conf = (sum(valid.values())/len(valid)) if valid else 0.5
    confidence = avg_conf if verdict == "FAKE" else 1.0 - avg_conf

    return {
        "label": verdict,
        "confidence": confidence,
        "model_type": "SOTA Ensemble Image",
        "heatmap": heatmap_b64,
        "fake_type": fake_type,
        "scores": {k: round(v, 4) for k, v in valid.items()}
    }

# ═══════════════════════════════════════════════════════════════════════
# VIDEO LOGIC (From Cell 6)
# ═══════════════════════════════════════════════════════════════════════

VIDEO_VISUAL_MODELS = [c for c in MODEL_REGISTRY if c.get('media', 'both') in ('both', 'video') and not c.get('_skip')]

def score_frames_with_model(cfg, frames_rgb):
    if cfg.get('_skip'): return []
    scores = []
    try:
        if cfg['type'] == 'dfbench':
            module_path, cls_name = cfg['cls'].rsplit('.', 1)
            mod = importlib.import_module(module_path)
            klass = getattr(mod, cls_name)
            model = load_dfbench_model(klass, cfg['yaml'], cfg['weights'])
            with torch.no_grad():
                for rgb in frames_rgb: scores.append(predict_dfbench(model, preprocess(rgb)))
            free_model(model)
        elif cfg['type'] == 'hf':
            pipe = load_hf_pipeline(cfg['task'], cfg['model_id'])
            for rgb in frames_rgb:
                r = pipe(Image.fromarray(rgb)); s = get_score(r, cfg['fake_labels'])
                if s is not None: scores.append(s)
            free_model(pipe)
        elif cfg['type'] == 'univfd':
            for rgb in frames_rgb:
                s = predict_univfd(Image.fromarray(rgb))
                if s is not None: scores.append(s)
    except Exception as e: print(f'FAILED: {e}')
    return scores

def execute_video_ensemble(video_path):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames_rgb, idx = [], 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        if idx % 10 == 0:
            face_rgb, _ = extract_face(frame)
            if face_rgb.shape[0] > 0 and face_rgb.shape[1] > 0:
                frames_rgb.append(face_rgb)
        idx += 1
    cap.release()

    if not frames_rgb:
        return {"label": "REAL", "confidence": 1.0, "model_type": "Video Analysis", "fake_type": "No Faces Found"}

    all_frame_scores = []; all_frame_cfgs = []
    for cfg in VIDEO_VISUAL_MODELS:
        fs = score_frames_with_model(cfg, frames_rgb)
        if fs:
            all_frame_scores.append(fs); all_frame_cfgs.append(cfg)

    _VW = {'xception': 0.8, 'f3net': 0.8, 'siglip': 0.5, 'vit face deepfake': 1.2, 'vit general ai': 1.5, 'npr': 1.0, 'vit ai vs deepfake': 1.0}
    visual_avg = 0.0; strong_signal = False; combined = np.array([])
    fake_frames_count = 0

    if all_frame_scores:
        min_len = min(len(fs) for fs in all_frame_scores)
        combined = np.mean([fs[:min_len] for fs in all_frame_scores], axis=0)
        fake_frames_count = int(np.sum(combined > 0.5))
        wsum, wtot = 0.0, 0.0
        for _cfg, _fs in zip(all_frame_cfgs, all_frame_scores):
            _avg = float(np.mean(_fs)); _fratio = sum(1 for s in _fs if s > 0.5) / max(len(_fs), 1)
            _w = next((v for k, v in _VW.items() if k in _cfg['name'].lower()), 1.0)
            wsum += _avg * _w; wtot += _w
            if _w >= 1.2 and _avg >= 0.65 and _fratio >= 0.40: strong_signal = True
        visual_avg = wsum / wtot if wtot > 0 else 0.0

    audio_score = None
    try:
        from moviepy.editor import VideoFileClip
        clip = VideoFileClip(video_path)
        if clip.audio:
            a_path = '/content/temp_audio.wav'
            clip.audio.write_audiofile(a_path, logger=None); clip.close()
            import librosa; audio_array, _ = librosa.load(a_path, sr=16000)
            _a_models = [('MelodyMachine/Deepfake-audio-detection-V2', ['fake', 'FAKE', 'LABEL_1']), ('Gustking/wav2vec2-large-xlsr-deepfake-audio-classification', ['fake', 'spoof'])]
            _a_scores = []
            for _mid, _lbls in _a_models:
                try:
                    _p = load_hf_pipeline('audio-classification', _mid)
                    _s = get_score(_p(audio_array), _lbls); free_model(_p)
                    if _s: _a_scores.append(_s)
                except: pass
            if _a_scores: audio_score = max(_a_scores)
            if os.path.exists(a_path): os.remove(a_path)
    except: pass

    final = (visual_avg * 0.6 + audio_score * 0.4) if audio_score else visual_avg
    fake_frame_ratio = (fake_frames_count / max(len(combined), 1)) if len(combined) > 0 else 0.0
    adjusted = final * 0.60 + fake_frame_ratio * 0.40
    is_fake = (strong_signal or adjusted > 0.50 or (fake_frame_ratio >= 0.55 and final >= 0.42))
    is_suspicious = (not is_fake and (adjusted > 0.36 or (fake_frame_ratio >= 0.35 and final >= 0.28)))

    if is_fake: verdict = 'FAKE'
    elif is_suspicious: verdict = 'SUSPICIOUS'
    else: verdict = 'REAL'

    # GENERATE HEATMAP + EXTRACTED FRAMES FOR UI
    heatmap_b64 = None
    original_heatmap_frame = None
    frame_samples = []

    if len(combined) > 0:
        fake_f, susp_f, real_f = [], [], []
        for i, score in enumerate(combined):
            if score > 0.5: fake_f.append((frames_rgb[i], score))
            elif score > 0.35: susp_f.append((frames_rgb[i], score))
            else: real_f.append((frames_rgb[i], score))
            
        if fake_f:
            top_img, top_score = max(fake_f, key=lambda x: x[1])
        elif susp_f:
            top_img, top_score = max(susp_f, key=lambda x: x[1])
        else:
            top_img, top_score = max(real_f, key=lambda x: x[1])
            
        if top_img is not None:
            original_heatmap_frame = _ndarray_to_base64_png(top_img)
            try:
                # generate_heatmap takes (face_tensor, face_rgb)
                hm = generate_heatmap(preprocess(top_img), top_img)
                if hm is not None: heatmap_b64 = _ndarray_to_base64_png(hm)
            except: pass
            
        fake_f.sort(key=lambda x: x[1], reverse=True)
        susp_f.sort(key=lambda x: x[1], reverse=True)
        
        for img, s in fake_f[:5]:
            b64 = _ndarray_to_base64_png(img)
            if b64: frame_samples.append({"image_b64": b64, "score": float(s), "type": "fake"})
            
        for img, s in susp_f[:5]:
            b64 = _ndarray_to_base64_png(img)
            if b64: frame_samples.append({"image_b64": b64, "score": float(s), "type": "suspicious"})

    audio_val = round(float(audio_score or 0), 4)
    vis_val = round(float(visual_avg), 4)

    return {
        "label": verdict,
        "confidence": round(float(final), 4),
        "model_type": "SOTA Ensemble Video Analysis",
        "heatmap": heatmap_b64,
        "original_heatmap_frame": original_heatmap_frame,
        "fake_type": "Audio/Visual Manipulation" if audio_score else "Visual Manipulation",
        "scores": {"Audio Score": audio_val, "Visual Score": vis_val},
        "frames_analyzed": len(frames_rgb),
        "frame_samples": frame_samples
    }


# ═══════════════════════════════════════════════════════════════════════
# MYMODEL CUSTOM LOGIC (Images Only for now)
# ═══════════════════════════════════════════════════════════════════════
def get_frequency_score(img_tensor):
    """Analyzes the High-Frequency spectrum for 'periodic noise' (AI artifacts)."""
    import torch.fft
    # Convert to grayscale for FFT
    gray = 0.299 * img_tensor[0] + 0.587 * img_tensor[1] + 0.114 * img_tensor[2]

    # Compute 2D FFT
    f = torch.fft.fft2(gray)
    fshift = torch.fft.fftshift(f)
    magnitude_spectrum = 20 * torch.log(torch.abs(fshift) + 1e-9)

    # Sample outer 10%
    h, w = magnitude_spectrum.shape
    mask = torch.ones_like(magnitude_spectrum)
    crow, ccol = h // 2, w // 2
    r = int(min(h, w) * 0.25)

    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    dist_from_center = torch.sqrt((x - ccol)**2 + (y - crow)**2)
    mask[dist_from_center < r] = 0

    high_freq_energy = (magnitude_spectrum * mask).sum() / mask.sum()
    return high_freq_energy.item(), magnitude_spectrum

def _run_custom_image(image_data):
    if custom_model is None: raise HTTPException(503, "Custom model not loaded. Run Cell 12.")
    img_pil = Image.open(io.BytesIO(image_data)).convert('RGB')
    
    # 1. Spatial Analysis (Global + Crop)
    try:
        import torchvision.transforms as transforms
        t_global = mymodel_eval_transforms(img_pil.resize((MYMODEL_IMAGE_SIZE, MYMODEL_IMAGE_SIZE), Image.LANCZOS))
        t_detail = mymodel_eval_transforms(transforms.CenterCrop(MYMODEL_IMAGE_SIZE)(img_pil))
        inputs = torch.stack([t_global, t_detail]).to(_DEVICE)
    except:
        inputs = mymodel_eval_transforms(img_pil.resize((MYMODEL_IMAGE_SIZE, MYMODEL_IMAGE_SIZE), Image.LANCZOS)).unsqueeze(0).to(_DEVICE)

    custom_model.eval()
    with torch.no_grad():
        logits = custom_model(inputs)
        probs = F.softmax(logits, dim=1)[:, 0] # Prob of FAKE
        spatial_fake_score = probs.mean().item()

    # 2. Frequency Analysis (FFT)
    import torchvision.transforms as transforms
    raw_tensor = transforms.ToTensor()(img_pil.resize((224, 224)))
    freq_energy, spec = get_frequency_score(raw_tensor)

    # Normalize freq_energy
    import math
    freq_fake_score = 1.0 / (1.0 + math.exp(-(freq_energy - 18)))

    # 3. Hybrid Decision
    final_score = (spatial_fake_score * 0.6) + (freq_fake_score * 0.4)
    THRESHOLD = 0.52
    verdict = "FAKE" if final_score > THRESHOLD else "REAL"

    # Heatmaps
    heatmap_fft_b64 = None
    try:
        spec_np = spec.numpy()
        spec_norm = (spec_np - spec_np.min()) / (spec_np.max() - spec_np.min() + 1e-9)
        cmap = plt.get_cmap('magma')
        rgba = cmap(spec_norm)
        rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
        heatmap_fft_b64 = _ndarray_to_base64_png(rgb)
    except: pass

    heatmap_b64 = None
    try:
        # Spatial GradCAM
        cam = GradCAM(model=custom_model, target_layers=[custom_model.backbone[-1]])
        img_np = np.array(img_pil.resize((224, 224))).astype(np.float32) / 255.0
        mask = cam(input_tensor=inputs[0:1])[0]
        vis = show_cam_on_image(img_np, mask, use_rgb=True)
        heatmap_b64 = _ndarray_to_base64_png(vis)
    except: pass
    
    original_b64 = _ndarray_to_base64_png(np.array(img_pil))

    return {
        "label": verdict,
        "confidence": round(final_score if verdict == "FAKE" else (1.0 - final_score), 4),
        "model_type": "MyModel Forensic Hybrid",
        "heatmap": heatmap_b64,
        "fft_heatmap": heatmap_fft_b64,
        "original_heatmap_frame": original_b64,
        "fake_type": "Spatial/Frequency Artifacts (GAN/Diffusion)" if verdict == "FAKE" else "None detected",
        "scores": {
            "Visual/Spatial Score": round(spatial_fake_score, 4),
            "Frequency Artifact Score": round(freq_fake_score, 4),
            "High Freq FFT Energy": round(float(freq_energy), 2)
        }
    }


# ═══════════════════════════════════════════════════════════════════════
# FASTAPI APPLICATION
# ═══════════════════════════════════════════════════════════════════════

app = FastAPI(title="Deepfake Detector API — v11")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
async def health_check(): return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...), mode: str = Form(...)):
    if mode not in ("ensemble", "custom"): raise HTTPException(422, "mode must be 'ensemble' or 'custom'")
    
    file_bytes = await file.read()
    content_type = file.content_type or ""
    
    is_video = "video" in content_type or file.filename.lower().endswith(('.mp4', '.avi', '.mov', '.webm'))

    if is_video:
        if mode == "custom":
            raise HTTPException(400, "MyModel currently only supports images.")
        
        temp_path = "/content/temp_api_video.mp4"
        with open(temp_path, "wb") as f:
            f.write(file_bytes)
        try:
            res = execute_video_ensemble(temp_path)
            if os.path.exists(temp_path): os.remove(temp_path)
            return res
        except Exception as e:
            if os.path.exists(temp_path): os.remove(temp_path)
            raise HTTPException(500, f"Video Processing Error: {str(e)}\n\n{traceback.format_exc()}")
    else:
        # Image Processing
        if mode == "ensemble":
            return execute_image_ensemble(file_bytes)
        else:
            return _run_custom_image(file_bytes)

# ═══════════════════════════════════════════════════════════════════════
# NGROK TUNNEL + SERVER LAUNCH
# ═══════════════════════════════════════════════════════════════════════

def _start_uvicorn():
    uvicorn.run(app, host="0.0.0.0", port=API_PORT, log_level="warning")

ngrok.kill()
if NGROK_TOKEN == "PASTE_YOUR_NGROK_TOKEN_HERE":
    print("⚠️  Set NGROK_TOKEN and re-run.")
else:
    ngrok.set_auth_token(NGROK_TOKEN)
    tunnel = ngrok.connect(API_PORT)
    print("=" * 62 + f"\nAPI LIVE: {tunnel.public_url}\n" + "=" * 62)
    threading.Thread(target=_start_uvicorn, daemon=True).start()
