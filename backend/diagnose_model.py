"""
Diagnostic script for Custom B4 model - why scores are near zero?
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from PIL import Image

def diagnose_custom_model():
    print("=" * 60)
    print("DIAGNOSTIC: Custom EfficientNet-B4 Model")
    print("=" * 60)
    
    # 1. Check checkpoint structure
    print("\n1. CHECKPOINT ANALYSIS")
    print("-" * 40)
    
    ckpt_path = "checkpoints/cnn_detector_v4_best.pth"
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    
    print(f"   Keys: {list(ckpt.keys())}")
    print(f"   Has model_config: {'model_config' in ckpt}")
    print(f"   Epoch: {ckpt.get('epoch', 'N/A')}")
    print(f"   Best val accuracy: {ckpt.get('best_val_acc', 'N/A')}")
    print(f"   Metrics: {ckpt.get('metrics', 'N/A')}")
    
    # Check state dict keys
    state_dict = ckpt.get('model_state_dict', ckpt)
    print(f"\n   State dict keys (first 5):")
    for i, key in enumerate(list(state_dict.keys())[:5]):
        print(f"      {key}: {state_dict[key].shape}")
    
    # Check classifier output layer
    classifier_weight_key = None
    for key in state_dict.keys():
        if 'classifier' in key and 'weight' in key and 'Linear' not in key:
            if state_dict[key].dim() == 2:  # Linear layer weight
                classifier_weight_key = key
    
    # Find the last linear layer
    print(f"\n   Looking for classifier output layer...")
    for key in state_dict.keys():
        if state_dict[key].dim() == 2:  # Linear layer
            shape = state_dict[key].shape
            if shape[0] == 2:  # Output size = 2 (binary classification)
                print(f"   Found output layer: {key} -> shape {shape}")
    
    # 2. Load model and test
    print("\n2. MODEL LOADING TEST")
    print("-" * 40)
    
    from src.models.cnn_detector import DeepfakeCNN
    
    model = DeepfakeCNN.load_from_checkpoint(ckpt_path, device='cpu')
    model.eval()
    
    print(f"   Model loaded successfully")
    print(f"   Classifier structure:")
    print(f"   {model.classifier}")
    
    # 3. Test with synthetic inputs
    print("\n3. INFERENCE TEST")
    print("-" * 40)
    
    # Create test input (224x224 as trained)
    test_input = torch.randn(1, 3, 224, 224)
    
    with torch.no_grad():
        logits = model(test_input)
        probs = torch.softmax(logits, dim=1)
        
    print(f"   Input shape: {test_input.shape}")
    print(f"   Output logits: {logits}")
    print(f"   Output probs: {probs}")
    print(f"   Class 0 (Real): {probs[0, 0]:.4f}")
    print(f"   Class 1 (Fake): {probs[0, 1]:.4f}")
    
    # Test with multiple random inputs to see variance
    print("\n   Testing 5 random inputs...")
    for i in range(5):
        test_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            logits = model(test_input)
            probs = torch.softmax(logits, dim=1)
        print(f"   Input {i+1}: Real={probs[0,0]:.4f}, Fake={probs[0,1]:.4f}")
    
    # 4. Test with actual image preprocessing
    print("\n4. PREPROCESSING TEST")
    print("-" * 40)
    
    from src.services.preprocessing import ImagePreprocessor
    
    preprocessor = ImagePreprocessor(image_size=224)
    
    # Create a test image
    test_pil = Image.fromarray(np.random.randint(0, 255, (380, 380, 3), dtype=np.uint8))
    tensor = preprocessor.preprocess(test_pil).unsqueeze(0)
    
    print(f"   Preprocessed tensor shape: {tensor.shape}")
    print(f"   Tensor min: {tensor.min():.4f}, max: {tensor.max():.4f}")
    print(f"   Tensor mean per channel: {tensor.mean(dim=(0,2,3))}")
    
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
    
    print(f"   Output probs: Real={probs[0,0]:.4f}, Fake={probs[0,1]:.4f}")
    
    # 5. Check for anomalies in weights
    print("\n5. WEIGHT STATISTICS")
    print("-" * 40)
    
    total_params = 0
    zero_params = 0
    nan_params = 0
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        zero_params += (param == 0).sum().item()
        nan_params += torch.isnan(param).sum().item()
    
    print(f"   Total parameters: {total_params:,}")
    print(f"   Zero parameters: {zero_params:,} ({100*zero_params/total_params:.2f}%)")
    print(f"   NaN parameters: {nan_params:,}")
    
    # Check classifier weights specifically
    print("\n   Classifier layer statistics:")
    for name, param in model.classifier.named_parameters():
        if param.dim() >= 1:
            print(f"   {name}: mean={param.mean():.6f}, std={param.std():.6f}, min={param.min():.4f}, max={param.max():.4f}")
    
    print("\n" + "=" * 60)
    print("DIAGNOSIS COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    diagnose_custom_model()
