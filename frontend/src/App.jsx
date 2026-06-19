import React, { useState, useCallback, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { predictFile } from './services/api';

/* ═══════════════════════════════════════════════════════════════════════
   ICONS (inline SVG helpers)
   ═══════════════════════════════════════════════════════════════════════ */
const ShieldIcon = ({ className }) => (
  <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
    <path strokeLinecap="round" strokeLinejoin="round" d="M12 2l7.5 4.5v5c0 5.25-3.15 10.13-7.5 11.5-4.35-1.37-7.5-6.25-7.5-11.5v-5L12 2z" />
    <path strokeLinecap="round" strokeLinejoin="round" d="M9 12l2 2 4-4" />
  </svg>
);

const BrainIcon = ({ className }) => (
  <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
    <path strokeLinecap="round" strokeLinejoin="round" d="M9.5 2a3.5 3.5 0 00-3.26 4.74A3.5 3.5 0 004 10.5a3.5 3.5 0 002.83 3.43A3.5 3.5 0 009.5 22h1V2h-1z" />
    <path strokeLinecap="round" strokeLinejoin="round" d="M14.5 2a3.5 3.5 0 013.26 4.74A3.5 3.5 0 0120 10.5a3.5 3.5 0 01-2.83 3.43A3.5 3.5 0 0114.5 22h-1V2h1z" />
  </svg>
);

const UploadIcon = ({ className }) => (
  <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
    <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
  </svg>
);

const ScanIcon = ({ className }) => (
  <svg className={className} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
    <path strokeLinecap="round" strokeLinejoin="round" d="M7 3H3v4m14-4h4v4M3 17v4h4m14 0h-4v-4m0 0H7" />
    <path strokeLinecap="round" strokeLinejoin="round" d="M3 12h18" />
  </svg>
);

/* ═══════════════════════════════════════════════════════════════════════
   CONFIDENCE GAUGE (SVG arc)
   ═══════════════════════════════════════════════════════════════════════ */
function ConfidenceGauge({ value = 0, label = 'FAKE', isFake }) {
  const radius = 70;
  const circumference = Math.PI * radius; // half-circle
  const progress = (value / 100) * circumference;
  const color = isFake ? '#ef4444' : '#10b981';

  return (
    <div className="flex flex-col items-center">
      <svg width="180" height="110" viewBox="0 0 180 110">
        {/* track */}
        <path
          d="M10 100 A70 70 0 0 1 170 100"
          fill="none"
          stroke="#1e293b"
          strokeWidth="12"
          strokeLinecap="round"
        />
        {/* progress */}
        <motion.path
          d="M10 100 A70 70 0 0 1 170 100"
          fill="none"
          stroke={color}
          strokeWidth="12"
          strokeLinecap="round"
          strokeDasharray={circumference}
          initial={{ strokeDashoffset: circumference }}
          animate={{ strokeDashoffset: circumference - progress }}
          transition={{ duration: 1.2, ease: 'easeOut' }}
          style={{ filter: `drop-shadow(0 0 8px ${color}80)` }}
        />
        {/* percentage text */}
        <text x="90" y="85" textAnchor="middle" className="fill-white text-2xl font-bold font-mono">
          {value.toFixed(1)}%
        </text>
      </svg>
      <motion.span
        initial={{ scale: 0 }}
        animate={{ scale: 1 }}
        transition={{ delay: 0.8, type: 'spring' }}
        className={`mt-1 text-2xl font-black tracking-widest ${isFake ? 'text-red-500' : 'text-emerald-400'}`}
        style={{ textShadow: `0 0 20px ${color}80` }}
      >
        {label}
      </motion.span>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════════════
   MODE CARD
   ═══════════════════════════════════════════════════════════════════════ */
function ModeCard({ id, title, subtitle, icon: Icon, selected, onClick, accentColor }) {
  return (
    <motion.button
      onClick={onClick}
      whileHover={{ scale: 1.03, y: -2 }}
      whileTap={{ scale: 0.98 }}
      className={`relative flex-1 min-w-[220px] p-5 rounded-2xl border text-left transition-colors duration-300 cursor-pointer overflow-hidden ${
        selected
          ? `border-${accentColor}-500/60 bg-${accentColor}-500/10`
          : 'border-cyber-border bg-cyber-card hover:border-slate-600'
      }`}
      style={selected ? {
        boxShadow: accentColor === 'cyan'
          ? '0 0 20px rgba(6,182,212,0.25)'
          : '0 0 20px rgba(236,72,153,0.25)',
        borderColor: accentColor === 'cyan' ? 'rgba(6,182,212,0.5)' : 'rgba(236,72,153,0.5)',
        background: accentColor === 'cyan' ? 'rgba(6,182,212,0.08)' : 'rgba(236,72,153,0.08)',
      } : {}}
    >
      {/* selection indicator */}
      <div className={`absolute top-3 right-3 w-3 h-3 rounded-full transition-colors ${
        selected
          ? accentColor === 'cyan' ? 'bg-cyan-400' : 'bg-pink-400'
          : 'bg-slate-700'
      }`}>
        {selected && (
          <span className={`absolute inset-0 rounded-full animate-pulse-ring ${
            accentColor === 'cyan' ? 'bg-cyan-400' : 'bg-pink-400'
          }`} />
        )}
      </div>

      <div className={`w-10 h-10 rounded-xl flex items-center justify-center mb-3 ${
        accentColor === 'cyan' ? 'bg-cyan-500/15' : 'bg-pink-500/15'
      }`}>
        <Icon className={`w-5 h-5 ${accentColor === 'cyan' ? 'text-cyan-400' : 'text-pink-400'}`} />
      </div>
      <h3 className="text-white font-semibold text-sm">{title}</h3>
      <p className="text-slate-400 text-xs mt-1 leading-relaxed">{subtitle}</p>
    </motion.button>
  );
}

/* ═══════════════════════════════════════════════════════════════════════
   MAIN APP
   ═══════════════════════════════════════════════════════════════════════ */
export default function App() {
  // Mode
  const [mode, setMode] = useState('ensemble');  // 'ensemble' | 'custom'

  // File
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [fileType, setFileType] = useState(null); // 'image' | 'video'
  const fileInputRef = useRef(null);

  // Processing state
  const [loading, setLoading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [error, setError] = useState(null);

  // Result from Colab
  const [result, setResult] = useState(null);

  /* ── File handling ─────────────────────────────────── */
  const handleFile = useCallback((f) => {
    if (!f) return;
    const isVideo = f.type.startsWith('video/');
    const isImage = f.type.startsWith('image/');
    if (!isVideo && !isImage) {
      setError('Please upload an image or video file.');
      return;
    }
    setFile(f);
    setFileType(isVideo ? 'video' : 'image');
    setPreview(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    handleFile(e.dataTransfer.files[0]);
  }, [handleFile]);

  const handleDragOver = useCallback((e) => { e.preventDefault(); }, []);

  /* ── Analyze ───────────────────────────────────────── */
  const handleAnalyze = useCallback(async () => {
    if (!file) return;
    setLoading(true);
    setUploadProgress(0);
    setError(null);
    setResult(null);

    try {
      const data = await predictFile(file, mode, setUploadProgress);
      setResult(data);
    } catch (err) {
      console.error(err);
      const msg =
        err.response?.data?.detail || err.message || 'Analysis failed — is the Colab server running?';
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, [file, mode]);

  /* ── Reset ─────────────────────────────────────────── */
  const handleReset = useCallback(() => {
    setFile(null);
    setPreview(null);
    setFileType(null);
    setResult(null);
    setError(null);
    setUploadProgress(0);
    if (fileInputRef.current) fileInputRef.current.value = '';
  }, []);

  /* ── Derive verdict info from Colab JSON ─────────────
     Colab returns: { label, confidence, model_type, heatmap }
     - label:      "FAKE" | "REAL"
     - confidence:  0.0 – 1.0  (we display as %)
     - model_type:  string describing which model ran
     - heatmap:     Base64-encoded PNG string (images only)
     ─────────────────────────────────────────────────── */
  const verdict = result && {
    label:      (result.label || '—').toUpperCase(),
    confidence: result.confidence != null ? result.confidence * 100 : 0,
    isFake:     (result.label || '').toUpperCase().includes('FAKE'),
    modelType:  result.model_type || null,
    heatmap:    result.heatmap || null,              // Base64 PNG from Colab
    fftHeatmap: result.fft_heatmap || null,          // Base64 PNG from FFT
    originalHeatmapFrame: result.original_heatmap_frame || null,
    breakdown:  result.scores || result.breakdown || result.details || result.model_scores || null,
    videoFrames: result.frames_analyzed || result.frames || null,
    frameSamples: result.frame_samples || null, // Array of { image_b64, score, type }
  };

  /* ═══════════════════════════════════════════════════ RENDER ═══════ */
  return (
    <div className="min-h-screen bg-cyber-bg relative overflow-hidden">
      {/* Background decorative elements */}
      <div className="fixed inset-0 pointer-events-none">
        <div className="absolute top-0 left-1/4 w-96 h-96 bg-cyan-500/5 rounded-full blur-3xl" />
        <div className="absolute bottom-0 right-1/4 w-96 h-96 bg-pink-500/5 rounded-full blur-3xl" />
        <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[800px] h-[800px] bg-gradient-radial from-cyan-500/3 to-transparent rounded-full" />
      </div>

      <div className="relative z-10 max-w-5xl mx-auto px-4 py-6">
        {/* ── HEADER ──────────────────────────────────── */}
        <motion.header
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          className="flex items-center justify-between mb-8"
        >
          <div className="flex items-center gap-3">
            <div className="relative">
              <div className="w-11 h-11 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 flex items-center justify-center">
                <ShieldIcon className="w-6 h-6 text-white" />
              </div>
              <div className="absolute -top-0.5 -right-0.5 w-3 h-3 bg-emerald-400 rounded-full border-2 border-cyber-bg" />
            </div>
            <div>
              <h1 className="text-xl font-bold text-white tracking-tight">DeepForensics</h1>
              <p className="text-xs text-slate-500 font-mono">v11 — GPU Inference Engine</p>
            </div>
          </div>

          {result && (
            <motion.button
              initial={{ opacity: 0, scale: 0.8 }}
              animate={{ opacity: 1, scale: 1 }}
              onClick={handleReset}
              className="px-4 py-2 rounded-lg bg-white/5 border border-slate-700 text-sm text-slate-300 hover:bg-white/10 hover:border-slate-500 transition-all"
            >
              ← New Scan
            </motion.button>
          )}
        </motion.header>

        {/* ── MODE SELECTION ──────────────────────────── */}
        <motion.section
          initial={{ opacity: 0, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="mb-6"
        >
          <h2 className="text-xs uppercase tracking-widest text-slate-500 font-mono mb-3">Detection Mode</h2>
          <div className="flex gap-4 flex-wrap">
            <ModeCard
              id="ensemble"
              title="SOTA Ensemble"
              subtitle="DeepfakeBench — multi-model ensemble with state-of-the-art accuracy"
              icon={ShieldIcon}
              selected={mode === 'ensemble'}
              onClick={() => setMode('ensemble')}
              accentColor="cyan"
            />
            <ModeCard
              id="custom"
              title="MyModel"
              subtitle="Custom GAN Detector — your proprietary detection architecture"
              icon={BrainIcon}
              selected={mode === 'custom'}
              onClick={() => setMode('custom')}
              accentColor="pink"
            />
          </div>
        </motion.section>

        {/* ── UPLOAD ZONE ─────────────────────────────── */}
        <motion.section
          initial={{ opacity: 0, y: 15 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="mb-6"
        >
          <h2 className="text-xs uppercase tracking-widest text-slate-500 font-mono mb-3">Media Input</h2>

          <div
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onClick={() => fileInputRef.current?.click()}
            className={`relative rounded-2xl border-2 border-dashed transition-all duration-300 cursor-pointer group ${
              file
                ? 'border-slate-700 bg-cyber-card p-4'
                : 'border-slate-700 hover:border-cyan-500/50 bg-cyber-card/50 hover:bg-cyan-500/5 p-10'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*,video/*"
              className="hidden"
              onChange={(e) => handleFile(e.target.files[0])}
            />

            {file ? (
              <div className="flex items-center gap-4">
                {/* Preview */}
                <div className="w-20 h-20 rounded-xl overflow-hidden bg-black/50 flex-shrink-0 border border-slate-700">
                  {fileType === 'image' ? (
                    <img src={preview} alt="Preview" className="w-full h-full object-cover" />
                  ) : (
                    <video src={preview} className="w-full h-full object-cover" muted />
                  )}
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-sm font-medium text-white truncate">{file.name}</p>
                  <p className="text-xs text-slate-500 mt-0.5">
                    {(file.size / (1024 * 1024)).toFixed(2)} MB · {fileType?.toUpperCase()}
                  </p>
                </div>
                <button
                  onClick={(e) => { e.stopPropagation(); handleReset(); }}
                  className="p-2 rounded-lg hover:bg-white/5 text-slate-500 hover:text-slate-300 transition-colors"
                >
                  ✕
                </button>
              </div>
            ) : (
              <div className="text-center">
                <UploadIcon className="w-10 h-10 text-slate-600 mx-auto mb-3 group-hover:text-cyan-400 transition-colors" />
                <p className="text-sm text-slate-400 mb-1">
                  Drop an image or video here, or <span className="text-cyan-400 underline underline-offset-2">browse</span>
                </p>
                <p className="text-xs text-slate-600">JPG, PNG, MP4, AVI, MOV — up to 500 MB</p>
              </div>
            )}
          </div>
        </motion.section>

        {/* ── ANALYZE BUTTON ──────────────────────────── */}
        <AnimatePresence>
          {file && !result && !loading && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              className="mb-6"
            >
              <motion.button
                whileHover={{ scale: 1.015 }}
                whileTap={{ scale: 0.985 }}
                onClick={handleAnalyze}
                className="w-full py-4 rounded-2xl font-semibold text-white text-sm tracking-wide flex items-center justify-center gap-2 transition-all"
                style={{
                  background: mode === 'ensemble'
                    ? 'linear-gradient(135deg, #0891b2, #0e7490, #06b6d4)'
                    : 'linear-gradient(135deg, #db2777, #be185d, #ec4899)',
                  boxShadow: mode === 'ensemble'
                    ? '0 4px 25px rgba(6,182,212,0.3)'
                    : '0 4px 25px rgba(236,72,153,0.3)',
                }}
              >
                <ScanIcon className="w-5 h-5" />
                Run Deepfake Analysis
              </motion.button>
            </motion.div>
          )}
        </AnimatePresence>

        {/* ── LOADING / PROGRESS ──────────────────────── */}
        <AnimatePresence>
          {loading && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="mb-6 rounded-2xl border border-slate-700 bg-cyber-card p-6"
            >
              <div className="flex items-center gap-4 mb-4">
                <div className="relative w-10 h-10">
                  <div className="absolute inset-0 rounded-full border-2 border-cyan-500/30" />
                  <div className="absolute inset-0 rounded-full border-2 border-transparent border-t-cyan-400 animate-spin" />
                  <ScanIcon className="absolute inset-0 m-auto w-4 h-4 text-cyan-400" />
                </div>
                <div className="flex-1">
                  <p className="text-sm font-medium text-white">
                    {uploadProgress < 100 ? 'Uploading media...' : 'Analyzing — GPU inference in progress...'}
                  </p>
                  <p className="text-xs text-slate-500 mt-0.5">
                    {fileType === 'video'
                      ? 'Video processing may take 1-3 minutes'
                      : 'Image analysis typically completes in ~5 seconds'}
                  </p>
                </div>
              </div>

              {/* Progress bar */}
              <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                <motion.div
                  className="h-full rounded-full"
                  style={{
                    background: 'linear-gradient(90deg, #06b6d4, #3b82f6)',
                    boxShadow: '0 0 10px rgba(6,182,212,0.5)',
                  }}
                  initial={{ width: '0%' }}
                  animate={{
                    width: uploadProgress < 100 ? `${uploadProgress}%` : '100%',
                  }}
                  transition={{ duration: 0.3 }}
                />
              </div>
              {uploadProgress < 100 && (
                <p className="text-right text-xs text-slate-500 mt-1 font-mono">{uploadProgress}%</p>
              )}
              {uploadProgress >= 100 && (
                <div className="mt-3 flex items-center gap-2">
                  <div className="flex gap-1">
                    {[0, 1, 2].map((i) => (
                      <motion.div
                        key={i}
                        className="w-1.5 h-1.5 rounded-full bg-cyan-400"
                        animate={{ opacity: [0.3, 1, 0.3] }}
                        transition={{ duration: 1.2, repeat: Infinity, delay: i * 0.2 }}
                      />
                    ))}
                  </div>
                  <span className="text-xs text-slate-500">Waiting for GPU results...</span>
                </div>
              )}
            </motion.div>
          )}
        </AnimatePresence>

        {/* ── ERROR ───────────────────────────────────── */}
        <AnimatePresence>
          {error && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0 }}
              className="mb-6 p-4 rounded-xl border border-red-500/30 bg-red-500/10 text-red-300 text-sm"
            >
              <p className="font-semibold mb-1">⚠ Analysis Error</p>
              <p className="text-red-400/80 text-xs">{error}</p>
            </motion.div>
          )}
        </AnimatePresence>

        {/* ── RESULTS ─────────────────────────────────── */}
        <AnimatePresence>
          {verdict && (
            <motion.section
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.5 }}
            >
              {/* Verdict Card */}
              <div
                className={`rounded-2xl border p-6 mb-6 relative overflow-hidden scanline ${
                  verdict.isFake
                    ? 'border-red-500/30 bg-gradient-to-br from-red-500/10 to-cyber-card'
                    : 'border-emerald-500/30 bg-gradient-to-br from-emerald-500/10 to-cyber-card'
                }`}
                style={{
                  boxShadow: verdict.isFake
                    ? '0 0 30px rgba(239,68,68,0.15)'
                    : '0 0 30px rgba(16,185,129,0.15)',
                }}
              >
                <div className="relative z-10">
                  <h2 className="text-xs uppercase tracking-widest text-slate-500 font-mono mb-4">Verdict</h2>
                  <div className="flex flex-col md:flex-row items-center gap-8">
                    {/* Gauge */}
                    <ConfidenceGauge
                      value={verdict.confidence}
                      label={verdict.label}
                      isFake={verdict.isFake}
                    />
                    {/* Details */}
                    <div className="flex-1 text-center md:text-left">
                      <p className="text-sm text-slate-400 mb-1">Confidence Score</p>
                      <p className="text-3xl font-bold font-mono text-white">
                        {verdict.confidence.toFixed(2)}
                        <span className="text-lg text-slate-500">%</span>
                      </p>
                      <p className="text-xs text-slate-500 mt-2">
                        Mode: <span className="text-slate-300">{mode === 'ensemble' ? 'SOTA Ensemble' : 'MyModel (Custom GAN)'}</span>
                      </p>
                      {verdict.modelType && (
                        <p className="text-xs text-slate-500 mt-1">
                          Model: <span className="text-slate-300 font-mono">{verdict.modelType}</span>
                        </p>
                      )}
                      {fileType === 'video' && verdict.videoFrames && (
                        <p className="text-xs text-slate-500 mt-1">
                          Frames analyzed: <span className="text-slate-300 font-mono">{verdict.videoFrames}</span>
                        </p>
                      )}
                    </div>
                  </div>
                </div>
              </div>

              {/* Heatmap Analysis Container (images / videos) */}
              {(verdict.heatmap || verdict.fftHeatmap || verdict.originalHeatmapFrame) && (
                <motion.div
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.3 }}
                  className="rounded-2xl border border-slate-700 bg-cyber-card p-5 mb-6"
                >
                  <h3 className="text-xs uppercase tracking-widest text-slate-500 font-mono mb-4">
                    {fileType === 'image' ? 'Grad-CAM Heatmap Analysis' : 'Top Suspicious Frame Heatmap'}
                  </h3>
                  <div className={`grid grid-cols-1 sm:grid-cols-2 ${verdict.fftHeatmap ? 'md:grid-cols-3' : ''} gap-4`}>
                    {/* Original */}
                    <div className="flex flex-col h-full">
                      <p className="text-[10px] uppercase tracking-wider text-slate-600 mb-2">
                        {fileType === 'image' ? 'Original' : 'Extracted Frame'}
                      </p>
                      <div className="flex-1 rounded-xl overflow-hidden border border-slate-700 bg-black/40 flex items-center justify-center min-h-[200px]">
                        {verdict.originalHeatmapFrame ? (
                          <img src={`data:image/png;base64,${verdict.originalHeatmapFrame}`} alt="Extracted Frame" className="w-full h-full object-contain" />
                        ) : fileType === 'image' ? (
                          <img src={preview} alt="Original" className="w-full h-full object-contain" />
                        ) : (
                          <video src={preview} className="w-full h-full object-contain" controls muted />
                        )}
                      </div>
                    </div>
                    {/* Heatmap */}
                    {verdict.heatmap && (
                      <div className="flex flex-col h-full">
                        <p className="text-[10px] uppercase tracking-wider text-slate-600 mb-2">Detection Heatmap</p>
                        <div className="flex-1 rounded-xl overflow-hidden border border-slate-700 bg-black/40 flex items-center justify-center min-h-[200px]">
                          <img
                            src={
                              verdict.heatmap.startsWith('data:')
                                ? verdict.heatmap
                                : `data:image/png;base64,${verdict.heatmap}`
                            }
                            alt="Grad-CAM Heatmap"
                            className="w-full h-full object-contain"
                          />
                        </div>
                      </div>
                    )}
                    {/* FFT Heatmap */}
                    {verdict.fftHeatmap && (
                      <div className="flex flex-col h-full">
                        <p className="text-[10px] uppercase tracking-wider text-slate-600 mb-2">Frequency Spectrum (FFT)</p>
                        <div className="flex-1 rounded-xl overflow-hidden border border-slate-700 bg-black/40 flex items-center justify-center min-h-[200px]">
                          <img
                            src={
                              verdict.fftHeatmap.startsWith('data:')
                                ? verdict.fftHeatmap
                                : `data:image/png;base64,${verdict.fftHeatmap}`
                            }
                            alt="FFT Spectrum Heatmap"
                            className="w-full h-full object-contain"
                          />
                        </div>
                      </div>
                    )}
                  </div>
                </motion.div>
              )}

              {/* Breakdown table */}
              {verdict.breakdown && (
                <motion.div
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.4 }}
                  className="rounded-2xl border border-slate-700 bg-cyber-card p-5 mb-6"
                >
                  <h3 className="text-xs uppercase tracking-widest text-slate-500 font-mono mb-4">
                    Model Breakdown
                  </h3>
                  <div className="space-y-3">
                    {Object.entries(verdict.breakdown).map(([key, val]) => {
                      const score = typeof val === 'number' ? val : val?.score ?? val?.confidence ?? 0;
                      const pct = score > 1 ? score : score * 100;
                      return (
                        <div key={key}>
                          <div className="flex justify-between text-xs mb-1">
                            <span className="text-slate-400 capitalize">{key.replace(/_/g, ' ')}</span>
                            <span className="text-slate-300 font-mono">{pct.toFixed(1)}%</span>
                          </div>
                          <div className="h-1.5 bg-slate-800 rounded-full overflow-hidden">
                            <motion.div
                              className="h-full rounded-full"
                              style={{
                                background: pct > 50
                                  ? 'linear-gradient(90deg, #ef4444, #f87171)'
                                  : 'linear-gradient(90deg, #10b981, #34d399)',
                              }}
                              initial={{ width: 0 }}
                              animate={{ width: `${Math.min(pct, 100)}%` }}
                              transition={{ duration: 0.8, delay: 0.5 }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </motion.div>
              )}

              {/* Video Frame Samples */}
              {fileType === 'video' && verdict.frameSamples && verdict.frameSamples.length > 0 && (
                <motion.div
                  initial={{ opacity: 0, y: 15 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.5 }}
                  className="rounded-2xl border border-slate-700 bg-cyber-card p-5 mb-6"
                >
                  <h3 className="text-xs uppercase tracking-widest text-slate-500 font-mono mb-4">
                    Extracted Frame Analysis
                  </h3>
                  <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-3">
                    {verdict.frameSamples.map((frame, idx) => {
                      const isFake = frame.score > 0.5;
                      const isSuspicious = frame.score > 0.35 && frame.score <= 0.5;
                      return (
                        <div key={idx} className="relative group">
                          <div className={`rounded-xl overflow-hidden border-2 ${isFake ? 'border-red-500/50' : isSuspicious ? 'border-yellow-500/50' : 'border-emerald-500/50'} bg-black/40`}>
                            <img src={`data:image/png;base64,${frame.image_b64}`} alt={`Frame ${idx}`} className="w-full h-auto object-cover aspect-square" />
                          </div>
                          <div className="absolute bottom-0 left-0 right-0 bg-black/80 backdrop-blur-md p-1.5 flex justify-center items-center">
                            <span className={`text-[10px] font-bold font-mono tracking-wider ${isFake ? 'text-red-400' : isSuspicious ? 'text-yellow-400' : 'text-emerald-400'}`}>
                              {(frame.score * 100).toFixed(1)}% {isFake ? 'FAKE' : isSuspicious ? 'SUSP' : 'REAL'}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </motion.div>
              )}

              {/* Raw JSON (collapsible) */}
              <motion.details
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                transition={{ delay: 0.6 }}
                className="rounded-2xl border border-slate-800 bg-cyber-card/50 mb-6"
              >
                <summary className="px-5 py-3 text-xs text-slate-500 cursor-pointer hover:text-slate-400 transition-colors font-mono">
                  Raw API Response ▸
                </summary>
                <pre className="px-5 pb-4 text-xs text-slate-400 overflow-x-auto font-mono leading-relaxed">
                  {JSON.stringify(result, null, 2)}
                </pre>
              </motion.details>
            </motion.section>
          )}
        </AnimatePresence>

        {/* ── FOOTER ──────────────────────────────────── */}
        <footer className="text-center py-8 mt-4">
          <p className="text-xs text-slate-600 font-mono">
            DeepForensics v11 — GPU Inference via Colab · {new Date().getFullYear()}
          </p>
        </footer>
      </div>
    </div>
  );
}
