"""Debug model loading and predictions."""
import torch
from pathlib import Path
from src.models.cnn_detector import DeepfakeCNN
from src.services.preprocessing import ImagePreprocessor

checkpoint_path = "checkpoints/cnn_detector_v4_best.pth"
print(f"Loading checkpoint: {checkpoint_path}")
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

# Check saved classifier weights
saved_classifier_9_weight = checkpoint['model_state_dict']['classifier.9.weight']
saved_classifier_9_bias = checkpoint['model_state_dict']['classifier.9.bias']
print(f"\n=== Saved checkpoint classifier.9 ===")
print(f"Weight shape: {saved_classifier_9_weight.shape}")
print(f"Bias: {saved_classifier_9_bias}")

# Create model and load weights
print("\n=== Creating model ===")
model = DeepfakeCNN(pretrained=False)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Check loaded weights
loaded_weight = model.classifier[9].weight
loaded_bias = model.classifier[9].bias
print(f"\n=== Loaded model classifier[9] ===")
print(f"Weight shape: {loaded_weight.shape}")
print(f"Bias: {loaded_bias}")

# Verify weights match
print(f"\nWeights match: {torch.allclose(saved_classifier_9_weight, loaded_weight)}")
print(f"Bias match: {torch.allclose(saved_classifier_9_bias, loaded_bias)}")

# Test prediction
preprocessor = ImagePreprocessor(image_size=380)

# Test on a fake image
fake_path = Path("data/test/fake/easy_100_1111.jpg")
pil_img = preprocessor.load_image(str(fake_path))
tensor = preprocessor.preprocess(pil_img).unsqueeze(0)

print(f"\n=== Testing on {fake_path.name} ===")
print(f"Input tensor shape: {tensor.shape}")
print(f"Input tensor range: [{tensor.min():.4f}, {tensor.max():.4f}]")

with torch.no_grad():
    # Get backbone features
    features = model.backbone(tensor)
    print(f"\nBackbone features shape: {features.shape}")
    print(f"Features range: [{features.min():.4f}, {features.max():.4f}]")
    print(f"Features mean: {features.mean():.4f}, std: {features.std():.4f}")

    # Get logits
    logits = model(tensor)
    print(f"\nLogits: {logits}")
    probs = torch.softmax(logits, dim=1)
    print(f"Probabilities: {probs}")
    print(f"  P(real): {probs[0, 0]:.6f}")
    print(f"  P(fake): {probs[0, 1]:.6f}")
