# DeepForensics: Multimodal Deepfake Detection

DeepForensics is a comprehensive, multi-model ensemble framework designed to detect AI-generated media across both image and video domains. It utilizes a highly efficient **Proxy-to-GPU architecture**, allowing you to run heavy State-of-the-Art (SOTA) deep learning models (MobileNetV2, Vision Transformers, FFT, Wav2Vec2) on a free Google Colab GPU, while interacting with the system through a sleek, localized React dashboard.

## 🏗️ System Architecture

1. **Colab GPU Backend:** Executes heavy tensor operations natively using PyTorch. Exposed to the internet via an Ngrok TCP tunnel.
2. **Local FastAPI Proxy:** A lightweight local intermediary (`/backend`) that securely forwards binary media payloads from the user's computer to the Colab tunnel.
3. **React Frontend Dashboard:** The user interface (`/frontend`) for drag-and-drop media upload, rendering Grad-CAM heatmaps, FFT frequency spectrums, and forensic reports.

---

## 🚀 Getting Started: Step-by-Step Guide

Follow these exact steps to run the DeepForensics pipeline on your local machine.

### Step 1: Upload the Model to Google Drive
The system relies on a custom-trained spatial model (`best_model.pth`).
1. Locate the `best_model.pth` file in the root directory of this repository.
2. Upload `best_model.pth` to the root folder of your **Google Drive** (or a specific folder, as long as you update the path string in the Colab notebook).

### Step 2: Start the Google Colab GPU Engine
Because deepfake detection requires significant VRAM, the heavy lifting is done on Colab.
1. Open the project's Colab Notebook (`DeepfakeBench_v11 (3)` script adapted for Colab).
2. Ensure your Colab runtime is set to **T4 GPU** (Runtime > Change runtime type > Hardware accelerator > T4 GPU).
3. **Mount your Google Drive** in the notebook so it can access the `best_model.pth` you uploaded in Step 1.
4. Add your **Ngrok Authtoken** to the notebook where requested. You can get a free token by making an account at [ngrok.com](https://ngrok.com/).
5. **Run all cells.** The final cell will start a Uvicorn FastAPI server and output a public Ngrok URL (e.g., `https://xxxx-xx-xx.ngrok-free.app`).
6. **Copy this Ngrok URL.** Keep this Colab tab open; this is your active GPU engine!

### Step 3: Configure and Run the Local FastAPI Proxy
This local proxy routes requests from your React frontend to the massive Colab backend.
1. Open a terminal and navigate to the backend folder:
   ```bash
   cd backend
   ```
2. Create or open the `.env` file in the `backend` directory and paste your Colab Ngrok URL:
   ```env
   COLAB_URL=https://xxxx-xx-xx.ngrok-free.app
   ```
3. Install the Python requirements:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the proxy server:
   ```bash
   uvicorn src.main:app --reload --port 8000
   ```
   *The proxy is now running on `http://localhost:8000`.*

### Step 4: Run the React Frontend
1. Open a **new** terminal window and navigate to the frontend folder:
   ```bash
   cd frontend
   ```
2. Install the necessary Node dependencies:
   ```bash
   npm install
   ```
3. Start the Vite development server:
   ```bash
   npm run dev
   ```
4. **Open your browser** to the URL provided (usually `http://localhost:5173`). 

---

## 🎯 Usage
1. Drag and drop an image or MP4 video into the DeepForensics dashboard.
2. Click **Start Analysis**.
3. The frontend will send the media to your local proxy, which silently bridges it over the internet to your Colab GPU.
4. View your highly detailed forensic report, including **Grad-CAM heatmaps** and **FFT Frequency fingerprints**!

## 🛠️ Technology Stack
* **Machine Learning:** PyTorch, MobileNetV2, Transformer Models (HuggingFace), OpenCV, Librosa (Audio)
* **Cloud/Networking:** Google Colab T4 GPU, Ngrok secure tunnels
* **Backend Proxy:** Python, FastAPI, Uvicorn
* **Frontend UI:** React 18, Vite, TailwindCSS, Framer Motion
