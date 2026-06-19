def plt_to_base64(img_np):
    """Converts a numpy RGB array to a base64 PNG string."""
    import base64
    import io
    from PIL import Image
    try:
        pil_img = Image.fromarray(img_np)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode('utf-8')
    except Exception as e:
        print(f"Error converting to base64: {e}")
        return None

def execute_video_ensemble(video_path: str):
    print("▶ Extracting audio...")
    extract_audio(video_path, TEMP_AUDIO_WAV)
    audio_score = predict_audio()
    
    print("▶ Extracting frames...")
    frames_rgb = extract_frames(video_path, num_frames=10)
    
    if not frames_rgb:
        return {"label": "ERROR", "confidence": 0, "model_type": "Video Analysis", "heatmap": None, "fake_type": "No face found"}
        
    fake_f, susp_f, real_f = [], [], []
    
    # Process frames with visual models
    for m_cfg in VIDEO_VISUAL_MODELS:
        s_fake, s_susp, s_real = score_frames_with_model(m_cfg, frames_rgb)
        fake_f.extend(s_fake)
        susp_f.extend(s_susp)
        real_f.extend(s_real)
        
    # Sort from highest fake probability to lowest
    fake_f.sort(key=lambda x: x[1], reverse=True)
    susp_f.sort(key=lambda x: x[1], reverse=True)
    real_f.sort(key=lambda x: x[1])

    # Find the single most fake frame to generate the heatmap
    vis_score = fake_f[0][1] if fake_f else (susp_f[0][1] if susp_f else (real_f[0][1] if real_f else 0.0))
    top_img, top_score = None, 0.0
    if fake_f: top_img, top_score = fake_f[0]
    elif susp_f: top_img, top_score = susp_f[0]
    elif real_f: top_img, top_score = real_f[0]
    
    heatmap_b64 = None
    original_b64 = None
    if top_img is not None:
        heatmap_cv = generate_heatmap(top_img, top_score)
        heatmap_b64 = image_to_base64(heatmap_cv)
        original_b64 = plt_to_base64(top_img)
        
    # Generate base64 arrays for the React frontend (Top 5 fake, Top 5 suspicious)
    frame_samples = []
    
    for img, s in fake_f[:5]:
        b64 = plt_to_base64(img)
        if b64: frame_samples.append({"image_b64": b64, "score": float(s), "type": "fake"})
        
    for img, s in susp_f[:5]:
        b64 = plt_to_base64(img)
        if b64: frame_samples.append({"image_b64": b64, "score": float(s), "type": "suspicious"})
        
    # Compute Final Scores
    audio_val = float(audio_score) if audio_score else 0.0
    vis_val = float(vis_score) if vis_score else 0.0
    if audio_score:
        avg_score = (audio_val * 0.4) + (vis_val * 0.6)
    else:
        avg_score = vis_val
        
    is_fake = avg_score > 0.5
    
    return {
        "label": "FAKE" if is_fake else "REAL",
        "confidence": float(avg_score),
        "model_type": "SOTA Ensemble Video Analysis",
        "heatmap": heatmap_b64,
        "original_heatmap_frame": original_b64,
        "fake_type": "Video manipulation detected" if is_fake else "None detected",
        "scores": {
            "Audio Score": audio_val,
            "Visual Score": vis_val
        },
        "frames_analyzed": len(frames_rgb),
        "frame_samples": frame_samples   # returning frame array for React!!
    }
