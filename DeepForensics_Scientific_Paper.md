# DeepForensics: A Hybrid Spatial-Frequency Approach to Multimodal Deepfake Detection in Images and Video

## Abstract
The rapid proliferation of highly realistic GenAI content—spanning Generative Adversarial Networks (GANs), Diffusion models, and sophisticated FaceSwap techniques—poses an unprecedented threat to digital trust and information integrity. While traditional visual artifact detection methods struggle to generalize across diverse generative architectures, and frequency-based methods often fail on heavily compressed media, a unified approach remains scarce. This paper introduces DeepForensics, a multimodal, multi-model ensemble framework designed to detect AI-generated media across both image and video domains. We present a novel hybrid detection architecture that fuses spatial texture analysis using a fine-tuned MobileNetV2 architecture (achieving 87.39% test accuracy on a 140,000-image dataset) with explicit mathematical frequency analysis (2D Fast Fourier Transform) to isolate periodic noise artifacts characteristic of GANs and Diffusion models. Furthermore, we deploy a State-of-the-Art (SOTA) ensemble capable of cross-referencing visual, behavioral, and audio signals to identify FaceSwaps, Diffusion art, and audio spoofing simultaneously. Finally, we present a highly efficient deployment architecture utilizing a React/FastAPI local proxy bridged to a Google Colab GPU backend via an Ngrok TCP tunnel, demonstrating a cost-effective, real-time forensic analysis pipeline equipped with Grad-CAM and FFT visual heatmaps.

---

## 1. Introduction
The democratization of artificial intelligence has led to the widespread availability of tools capable of generating hyper-realistic synthetic media, commonly known as "deepfakes." From political misinformation to financial fraud, the malicious application of these technologies necessitates the development of robust, real-time forensic detection systems. 

Current deepfake generation techniques fall into several broad categories: Identity Swapping (FaceSwap, DeepFaceLab), Face Reenactment, and entirely synthetic generation via Generative Adversarial Networks (e.g., StyleGAN2, ProGAN) or Latent Diffusion models (e.g., Stable Diffusion, Midjourney, DALL-E 3). Because these diverse generators leave drastically different forensic footprints, a single monolithic detection model is fundamentally insufficient. DeepForensics was engineered to address this critical gap by employing a multimodal ensemble strategy, coupling a custom-trained hybrid spatial-frequency neural network with a suite of domain-specific state-of-the-art (SOTA) detectors sourced from leading academic literature (CVPR 2023/2024).

---

## 2. Context and Problematic
The core problematic in deepfake detection lies in the "cat-and-mouse" dynamic between generative methods and forensic classifiers.
1. **Generative Diversity:** A model trained exclusively to detect GAN-upsampling anomalies (e.g., grid-like frequency artifacts) will consistently fail when presented with a Diffusion-generated image, as the underlying noise generation process (iterative denoising) is statistically entirely different from transpose convolution.
2. **Compression Degradation:** High-frequency artifacts—the primary fingerprint of many AI generators—are frequently destroyed or heavily obfuscated when media is compressed and transmitted over standard social networks (e.g., WhatsApp, X/Twitter).
3. **Hardware Constraints:** Running multiple Vision Transformers (ViTs), heavy CNNs, and audio classification models simultaneously requires significant GPU VRAM (typically >12GB), making local deployment prohibitively expensive for standard investigators or end-users.

---

## 3. Related Work
Historically, deepfake detection has relied heavily on spatial analysis. Early work utilized simple Convolutional Neural Networks (CNNs) like `MesoNet` or `XceptionNet` (FaceForensics++) to detect blending boundaries in FaceSwap videos. 

More recent literature has explored the frequency domain. Models like `F3Net` have demonstrated that upsampling blocks in GANs introduce specific periodic artifacts that are glaringly obvious in the Discrete Cosine Transform (DCT) or Fourier domain. 

Simultaneously, the release of large-scale foundation models like CLIP (Contrastive Language-Image Pretraining) has enabled zero-shot detection of synthetic media. Works such as `UniversalFakeDetect (UnivFD)` (CVPR 2023) utilize CLIP's rich semantic space to detect unseen GAN architectures without explicit fine-tuning. Furthermore, `NPR` (CVPR 2024) introduced Nearest-Pixel Residual feature extraction to dramatically improve generalization across diverse generators by forcing the network to focus on high-frequency noise gradients rather than spatial semantics. 

---

## 4. Methodology

The methodology of DeepForensics is structured around a rigorous data pipeline, the application of state-of-the-art deep learning paradigms, and a specialized mathematical signal processing hybrid.

### 4.1 Problem Statement and Data Characteristics
The objective is to classify an input media file $x$ (image or video) as $Y \in \{Real, Fake\}$ while simultaneously identifying the specific manipulation type (e.g., Audio Spoofing, Diffusion GAN, Face Reenactment) and visually isolating the manipulated regions via Gradient-weighted Class Activation Mapping (Grad-CAM) or spectral heatmaps. 

### 4.2 Data Collection and Merging
High-performance deep learning models require immense volumes of diverse, balanced data to generalize effectively. 
- **Dataset Composition:** The training dataset for our baseline architecture ("MyModel") comprised exactly 140,000 images representing a balanced distribution of authentic human portraiture and highly realistic GAN-generated faces. 
- **Data Source:** This dataset was systematically sourced and merged from a massive Kaggle Real vs. Fake corpus. It uniquely includes human faces across various lighting conditions, poses, ethnicities, and resolutions alongside highly deceptive GAN outputs.
- **Data Splitting & Augmentation:** The dataset was meticulously partitioned into independent Training, Validation, and Test sets. To prevent convolutional memorization and enforce generalizability, aggressive data augmentation was applied during the training phase, including `RandomHorizontalFlip` (50% probability), `RandomRotation` (±10 degrees to preserve facial structure), and `ColorJitter` (modulating brightness, contrast, and saturation by 20%, and hue by 5%).

### 4.3 Deep Learning Methods Applied
To comprehensively secure the digital landscape against diverse manipulation techniques, DeepForensics integrates multiple distinct Deep Learning architectural paradigms concurrently. It does not rely on a single algorithm, but rather a spectrum of topologies:

1. **Convolutional Neural Networks (CNNs) & Depthwise Separability:** 
   Our primary spatial feature extractor applies `MobileNetV2`. Unlike traditional standard convolutions which are computationally heavy, MobileNetV2 utilizes *Inverted Residual blocks* and *depthwise separable convolutions*. This dramatically minimizes the parameter footprint while retaining intense feature resolution capability. By extracting localized pixel gradients, this CNN excels at finding boundary blending errors (common in FaceSwap) and unnatural pixel transitions.
2. **Vision Transformers (ViTs) & Self-Attention:** 
   To detect diffusion-generated (Midjourney, DALL-E) artifacts, standard CNNs often fail due to their limited receptive field. We deployed Vision Transformers (e.g., `SwinV2`, `SigLIP`). ViTs slice images into patches and apply *Multi-Head Self-Attention*, allowing the model to weigh the relationship between distant pixels globally. This mathematically enables the detection of "structural impossibilities"—such as asymmetrical reflections in irises or misaligned background architecture—which diffusion models frequently hallucinate.
3. **Zero-Shot Contrastive Learning (CLIP):** 
   Using `UniversalFakeDetect (UnivFD)`, we applied a CLIP `ViT-L/14` linear probe. CLIP was trained on 400 million image-text pairs to project text and images into a shared semantic latent space. By passing an image into this space, UnivFD can evaluate its "semantic authenticity" and reliably segregate pristine photographs from GANs without ever being explicitly trained on that specific GAN.
4. **Self-Supervised Audio Transformers:** 
   Audio deepfakes (spoofing/voice cloning) lack visual artifacts entirely. We deployed `Wav2Vec2-Large-XLSR`. This model processes raw 1D audio waveforms using 1D temporal convolutions mapping into a massive Transformer network. Because it was trained using self-supervised contrastive masking, it learned to understand the biological continuity of human speech, making it extraordinarily sensitive to the unnatural phase-coherence and vocoder glitches present in AI voice generation.

### 4.4 Custom Model Architecture: The "MyModel" MobileNetV2 Pipeline
To establish a robust baseline specifically against hyper-realistic GANs, we engineered "MyModel," a custom spatial classifier trained on the 140,000-image dataset.

**Architecture & Transfer Learning:**
- **Backbone:** We utilized the `MobileNetV2` feature extractor (outputting a $1280 \times 7 \times 7$ tensor for a standard $224 \times 224$ input). The backbone was initialized with `IMAGENET1K_V1` weights, and all parameters were strictly frozen (`requires_grad = False`). This preserves the rich visual semantics learned on ImageNet and dramatically speeds up convergence.
- **Custom Classification Head:** Attached to the frozen backbone is a fully trainable custom head designed from scratch:
  1. `AdaptiveAvgPool2d(1, 1)`: Aggregates spatial information to a $1 \times 1$ dimension.
  2. `Flatten()`: Reduces the 1280-d tensor to a 1D vector.
  3. `Linear(1280, 512)`: Projects features to a dense 512-dimensional space.
  4. `BatchNorm1d(512)`: Normalizes activations per mini-batch to reduce internal covariate shift.
  5. `ReLU` & `Dropout(p=0.5)`: Introduces non-linearity while randomly zeroing 50% of neurons to prevent co-adaptation.
  6. `Linear(512, 2)`: The final classification output logits (Real vs. Fake).

**Training Hyperparameters:**
The network was trained with a **Batch Size of 32** over **10 Epochs**, achieving convergence rapidly via transfer learning. Optimization was driven by the **Adam Optimizer** executing a Learning Rate of $LR = 10^{-4}$ alongside an L2 weight decay of $10^{-4}$. A `ReduceLROnPlateau` scheduler (factor 0.5, patience 3) dynamically monitored validation accuracy to step down the learning rate automatically.

### 4.5 The Hybrid Spatial-Frequency Approach (Custom Implementation)
While deep neural networks act as powerful "black-box" classifiers, they are prone to adversarial evasion. We coupled the CNN spatial analysis with an explicit, interpretable mathematical algorithm: the **2D Fast Fourier Transform (FFT)**.

AI-generated images—particularly from GANs—exhibit unnatural spectral energy distribution due to transpose-convolution upscaling.
1. The 2D FFT is computed and shifted via `torch.fft.fftshift`, placing the zero-frequency component at the center.
2. The magnitude spectrum is extracted: $\mathcal{M}(u, v) = 20 \log(|F_{shift}| + 10^{-9})$.
3. A high-pass circular mask clears the central natural low frequencies ($r < 0.25 \min(h, w)$). 
4. The remaining High-Frequency Energy is computed.
Through empirical tuning, we established a heuristic threshold ($Energy \approx 18$). The final predictive score is a weighted expert ensemble: $Target = (SpatialScore_{MobileNet} \times 0.60) + (FreqScore_{FFT} \times 0.40)$.

### 4.6 The Comprehensive SOTA Ensemble (DeepfakeBench & HuggingFace)
For comprehensive multi-threat detection in the "SOTA Ensemble" mode, DeepForensics integrates 9 distinct visual models running concurrently alongside its audio engines to cover every known generative threat vector:

1. **Xception (FaceSwap / Reenactment):** A DeepfakeBench implementation trained specifically to identify intra-face blending boundaries and localized warping artifacts typical of FaceSwap.
2. **F3Net (Frequency Forgery):** Explicitly targets frequency anomalies introduced during face forgery.
3. **SigLIP (AI Portrait / Anchor System):** A highly semantic Contrastive Language-Image model. A unique contribution of this architecture is the "Anchor" weighting logic: if SigLIP evaluates an image as extremely pristine (Score < 15%), it acts as an overriding "Real Face Anchor," suppressing false-positive microscopic noise generated by the other models.
4. **ViT Face Deepfake v2:** A specialized Vision Transformer fine-tuned to classify human face manipulations.
5. **ViT General AI detector:** Detects pure structural spatial anomalies generated by early latent diffusion architectures.
6. **NPR (GAN upsampling — CVPR 2024):** Computes nearest-pixel residuals to discard spatial semantics entirely, forcing an underlying ResNet to classify pure interpolation noise gradients, allowing zero-shot generalization to unseen ProGAN and StyleGAN outputs.
7. **ViT AI vs Deepfake vs Real (3-class):** A multi-class topology handling complex categorizations distinguishing between AI Art (fully synthetic) and Deepfake (manipulated real human).
8. **haywoodsloan SwinV2 (SD/MJ/DALL-E):** Incorporating Swin Transformers utilizing Shifted Windows, this massive model is continuously fine-tuned on hundreds of thousands of images to detect structural impossibilities (e.g., 6 fingers, intersecting geometry) unique to modern latent diffusion (Midjourney v6, Stable Diffusion, DALL-E 3).
9. **UnivFD (Unseen GANs — CVPR 2023):** Employs a zero-shot CLIP (`ViT-L/14`) linear probe. By projecting images into a vision-language latent space, UnivFD reliably segregates pristine photographs from GANs based on semantic inconsistency (detecting unseen GANs without explicit fine-tuning).

### 4.7 Advantages of Using These Models
The deliberate selection and amalgamation of these specific algorithms introduces profound advantages:
- **Defense-in-Depth:** If a hyper-realistic FaceSwap bypasses the Transformer due to perfect semantic structure, the CNN will catch the microscopic blending artifacts. If an image is heavily compressed (destroying CNN pixel cues), the Zero-Shot CLIP semantic probe will detect the generated anomaly.
- **Domain Independence:** Using frequency domains (FFT/F3Net) allows the system to detect synthetic media regardless of the specific software (StyleGAN vs. Midjourney) used to generate it, avoiding the classic trap of overfitting to a specific training dataset.
- **Interpretable Forensics:** Models like MobileNetV2 mathematically permit Grad-CAM (Gradient-weighted Class Activation Mapping). This provides human analysts with visual heatmaps of the exact manipulated pixel zones, transforming black-box probabilities into court-admissible visual evidence.

---

## 5. Results and Implementation

### 5.1 Model Performance Evaluation
The custom MobileNetV2 spatial pipeline ("MyModel") converged successfully on the 140,000 image dataset.
- **Final Test Accuracy:** **87.39%**.
When integrated with the mathematical FFT frequency equation, the combined generalizability on unseen, highly-compressed GAN outputs improved significantly, dramatically lowering the false-positive rate on dense natural textures (e.g., woven fabric, grass) that typically confuse pure-CNN classifiers.

### 5.2 Inference Efficiency
Deep neural networks are computationally expensive. We achieved remarkable inference efficiency through software engineering optimization:
- **Batched Processing & Pin Memory:** Leveraging PyTorch's `pin_memory=True` and non-blocking CUDA transfers, frames are streamed to the NVIDIA T4 GPU seamlessly, preventing bandwidth bottlenecks.
- **Gradient Freezing:** Evaluation is explicitly scoped within `torch.no_grad()`, reducing GPU VRAM consumption by >50% and doubling inference speed per frame.
- **Memory Hot-Swapping:** Heavy foundation models (like CLIP ViT-L/14) are loaded securely into GPU VRAM once and persisted, granting immediate zero-shot access, while smaller task-specific CNNs are rapidly re-allocated in memory space on demand. 
Consequently, the hybrid spatial-frequency forward pass evaluates at less than 15ms per frame on a T4 accelerator.

### 5.3 System Integration and Real-World Testing
The DeepForensics system transcends standard academic environments by supporting seamless end-to-end integration for real-world forensic pipelines.
- **Robust Video Slicing:** Videos are rarely deepfaked in their entirety. The system implements temporal striding, extracting 1 frame every 10 frames, and deploying the `dlib` 81-landmark facial cascade to precisely isolate faces regardless of orientation or lighting.
- **Audio/Visual Fusion:** The audio track is mathematically stripped using `moviepy`, down-mixed, and passed to Wav2Vec2. The final verdict is not a naive average, but a highly sensitive fusion: if >40% of frames are fake, or if Audio Spoofing triggers a >90% confidence score, the media is universally flagged.
- **Adversarial Real-World Tests:** In real-world adversarial testing using contemporary viral media (e.g., highly compressed social media videos, political voice-cloning propaganda layered over static images), DeepForensics exhibited remarkable resilience. While low-bitrate compression (e.g., WhatsApp re-encoding) naturally obscured high-frequency FFT metrics, the system seamlessly fell back onto semantic structural analysis (ViT) and audio vocoder phase analysis, correctly identifying the multi-modal forgery.

---

## 6. Application Architecture

To democratize access to this massive multi-model compute pipeline (which frequently requires >12GB of VRAM to load all models concurrently), we engineered a decentralized, "Proxy-to-GPU" architecture.

### 6.1 Backend Architecture (FastAPI & Ngrok)
The heavy tensor operations execute entirely on a remote **Google Colab T4 GPU instance**.
- A FastAPI `uvicorn` server runs natively inside the Colab notebook (`full_updated_cell13.py`).
- `pyngrok` exposes this local Colab process to the public internet via a secure, dynamically generated TCP tunnel.
- A lightweight local FastAPI intermediary proxy (`backend/src/main.py`) handles multipart-form data ingestion from the user. It intercepts the payload, configures necessary Ngrok bypass headers (`ngrok-skip-browser-warning`), and securely forwards the binary media over the tunnel.

### 6.2 Frontend Architecture (React.js & Tailwind)
The user interface was constructed using React and Framer Motion, adhering to a "Cyber-Forensic" UX paradigm. The UI dynamically interrogates the backend's JSON payload to render:
1. **Original Frame / Extracted Crop.**
2. **Grad-CAM Heatmap:** Visualizing the specific spatial coordinate errors that activated the deep learning backbone.
3. **Frequency Spectrum (FFT):** Rendering the Magna-colormapped magnitude spectrum tensor as a visual "fingerprint."
4. **Forensic Frame Gallery:** Extracting the top localized frames—ranked by manipulation confidence—for human analyst review. 

### 6.3 Data Flow Overview
1. User drops an MP4 into the local React Dashboard.
2. React asynchronously posts the multi-part BLOB to the Local FastAPI Proxy.
3. Proxy streams the payload to the Ngrok Colab URL.
4. Colab decodes the media, concurrently triggering `librosa` audio extraction and `dlib` spatial cropping.
5. Tensor evaluations execute across MobileNetV2, FFT, and the HuggingFace/DeepfakeBench SOTA ensemble in VRAM.
6. A structured JSON forensic report—containing base64 HTML-encoded analytics—is dynamically returned downstream and painted into the Frontend DOM.

### 6.4 Future Predictions in Application Architecture
As computational complexity continues to exponentialize, the traditional client-server architecture deployed in deepfake detection will evolve rapidly. 
- **Edge-Cloud Synergy:** Future iterations of the DeepForensics architecture will likely migrate toward a decentralized Edge-Cloud framework. Lightweight localized models (e.g., quantized MobileNetV2 architectures compiled to ONNX or WebGPU) will execute instantly inside the user's browser for initial triage. Only mathematically ambiguous, highly sophisticated forgeries will be escalated to the heavy AWS/Colab GPU backend for advanced ViT and Audio evaluation, exponentially reducing cloud latency and cost.
- **Adaptive Model Meshes:** The backend architecture will adopt continuous learning loops. If the system flags an entirely novel generation artifact, the FastAPI architecture will cache the media into an isolated data lake, triggering an automatic weak-supervision fine-tuning job on the cloud GPU during idle hours to inoculate the entire ensemble against the new threat vector dynamically.

---

## 7. Discussion
The deployment of DeepForensics highlights a crucial operational reality: no single neural network architecture can secure the digital ecosystem. While ViT-based models excel at identifying diffusion-generated anomalies, they occasionally hallucinate on highly-structured authentic photography. Our implementation of the "SigLIP Anchor" system—aggressively vetoing false positives if semantic confidence in reality is extremely high—dramatically stabilized the ensemble's predictability in unconstrained environments.

Furthermore, the introduction of explicit mathematical checkpoints (FFT tracking periodic transpose convolutions) alongside neural evaluation provides a "white-box" sanity check against deep learning "black-box" decision-making. Providing forensic analysts with interpretable evidence (Grad-CAM spatial overlays and FFT frequency heatmaps) empowers rigorous human-in-the-loop verification over pure automated rejection.

---

## 8. Conclusion and Future Work
DeepForensics presents a comprehensive, production-ready framework for real-time deepfake analysis. By fusing a custom-trained, 87.39% accurate spatial MobileNetV2 CNN with a 2D FFT periodic noise algorithm, and integrating an extensive visual-audio SOTA ensemble, the system aggressively categorizes an immense spectrum of generative threats. The implementation of an Ngrok-bridged Colab backend proves that high-performance, multi-model forensic analysis can be practically delivered to end-users without requiring prohibitively expensive local computation hardware.

### Future Work
As generative architectures transition toward fully temporally consistent diffusion pathways (e.g., OpenAI Sora, Veo 3), intra-frame spatial analysis will yield diminishing returns. Future iterations of DeepForensics will prioritize explicit temporal analysis:
1. **Recurrent Neural Networks (RNNs/LSTMs):** Tracking inconsistencies in macro micro-expressions and blinking biometrics over continuous sequences of frames.
2. **Remote Photoplethysmography (rPPG):** Detecting asynchronous biological human blood-flow patterns across the skin surface, an underlying physiological metric currently impossible for generative AI to reliably simulate.
