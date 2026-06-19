"""Debug GradCAM to find why heatmap is always in same location."""
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from src.models.cnn_detector import create_cnn_detector
from src.services.preprocessing import ImagePreprocessor

# Load model
print("Loading model...")
model = create_cnn_detector(
    checkpoint_path="checkpoints/cnn_detector_v4_best.pth",
    device="cpu"
)
model.eval()

# Check backbone structure
print("\n=== Model Structure ===")
print(f"Has backbone: {hasattr(model, 'backbone')}")

backbone = model.backbone
print(f"Has conv_head: {hasattr(backbone, 'conv_head')}")
print(f"Has blocks: {hasattr(backbone, 'blocks')}")

if hasattr(backbone, 'conv_head'):
    print(f"conv_head type: {type(backbone.conv_head)}")
    print(f"conv_head: {backbone.conv_head}")

# Find what layer GradCAM would use
target_layers = []
if hasattr(backbone, 'conv_head'):
    target_layers = [backbone.conv_head]
    print(f"\nUsing conv_head as target layer")
elif hasattr(backbone, 'blocks'):
    target_layers = [backbone.blocks[-1]]
    print(f"\nUsing last block as target layer")

print(f"Target layer: {target_layers}")

# Test GradCAM
print("\n=== Testing GradCAM ===")
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    # Create CAM
    cam = GradCAM(model=model, target_layers=target_layers)

    # Load and preprocess image
    preprocessor = ImagePreprocessor(image_size=224)
    img_path = "data/test/fake/easy_103_1111.jpg"
    pil_img = preprocessor.load_image(img_path)
    input_tensor = preprocessor.preprocess(pil_img).unsqueeze(0)

    print(f"Input tensor shape: {input_tensor.shape}")

    # Get prediction first
    with torch.no_grad():
        output = model(input_tensor)
        pred_class = output.argmax(dim=1).item()
        probs = torch.softmax(output, dim=1)
        print(f"Prediction: class={pred_class}, probs={probs}")

    # Generate CAM
    targets = [ClassifierOutputTarget(pred_class)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)

    print(f"\nCAM output shape: {grayscale_cam.shape}")
    print(f"CAM min: {grayscale_cam.min():.4f}, max: {grayscale_cam.max():.4f}")
    print(f"CAM mean: {grayscale_cam.mean():.4f}, std: {grayscale_cam.std():.4f}")

    # Check where the maximum values are
    cam_2d = grayscale_cam[0]
    max_idx = np.unravel_index(np.argmax(cam_2d), cam_2d.shape)
    print(f"\nMax activation at: row={max_idx[0]}, col={max_idx[1]} (of shape {cam_2d.shape})")
    print(f"Top-right quadrant mean: {cam_2d[:cam_2d.shape[0]//2, cam_2d.shape[1]//2:].mean():.4f}")
    print(f"Bottom-left quadrant mean: {cam_2d[cam_2d.shape[0]//2:, :cam_2d.shape[1]//2].mean():.4f}")
    print(f"Center mean: {cam_2d[cam_2d.shape[0]//4:3*cam_2d.shape[0]//4, cam_2d.shape[1]//4:3*cam_2d.shape[1]//4].mean():.4f}")

except ImportError as e:
    print(f"GradCAM not available: {e}")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
