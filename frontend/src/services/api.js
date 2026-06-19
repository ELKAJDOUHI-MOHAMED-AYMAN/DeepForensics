import axios from 'axios';

const api = axios.create({
  baseURL: '/api',
  timeout: 300_000, // 5 min — videos can take a while on Colab GPU
});

/**
 * Send a file (image or video) to the local FastAPI proxy → Colab for deepfake detection.
 *
 * @param {File}   file  - The media file to analyse.
 * @param {string} mode  - "ensemble" | "custom"  (MUST match exactly — Colab uses this to pick the model)
 * @param {(pct: number) => void} onProgress - upload progress callback (0-100)
 * @returns {Promise<object>} Colab JSON: { label, confidence, model_type, heatmap }
 */
export async function predictFile(file, mode = 'ensemble', onProgress) {
  const form = new FormData();
  form.append('file', file);
  form.append('mode', mode);  // "ensemble" or "custom" — sent as form field

  const { data } = await api.post('/predict', form, {
    // Do NOT manually set Content-Type — axios will set it with the correct
    // multipart boundary automatically.  Overriding it breaks the boundary.
    onUploadProgress: (e) => {
      if (onProgress && e.total) {
        onProgress(Math.round((e.loaded * 100) / e.total));
      }
    },
  });
  return data;
}

export default api;
