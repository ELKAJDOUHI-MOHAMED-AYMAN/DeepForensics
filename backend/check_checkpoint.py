"""Check checkpoint contents."""
import torch
from pathlib import Path

checkpoint_path = "checkpoints/cnn_detector_v4_best.pth"
print(f"Loading checkpoint: {checkpoint_path}")
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

print(f"\nCheckpoint keys: {checkpoint.keys()}")

print(f"\nEpoch: {checkpoint.get('epoch', 'N/A')}")
print(f"Best Val Accuracy: {checkpoint.get('best_val_acc', 'N/A')}")
print(f"Best Val Loss: {checkpoint.get('best_val_loss', 'N/A')}")

if 'metrics' in checkpoint:
    print(f"\nMetrics: {checkpoint['metrics']}")

# Check classifier weights
if 'model_state_dict' in checkpoint:
    sd = checkpoint['model_state_dict']

    # Find classifier keys
    classifier_keys = [k for k in sd.keys() if 'classifier' in k]
    print(f"\nClassifier keys: {classifier_keys}")

    if 'classifier.4.weight' in sd:
        w = sd['classifier.4.weight']
        b = sd.get('classifier.4.bias', None)
        print(f"\nClassifier final layer:")
        print(f"  Weight shape: {w.shape}")
        print(f"  Weight[0] (class 0 'real'): mean={w[0].mean():.4f}, std={w[0].std():.4f}")
        print(f"  Weight[1] (class 1 'fake'): mean={w[1].mean():.4f}, std={w[1].std():.4f}")
        if b is not None:
            print(f"  Bias: {b}")
