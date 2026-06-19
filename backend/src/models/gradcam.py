"""
GradCAM Visualization for Deepfake Detection.
Pure PyTorch implementation - no external grad-cam package required.
Generates visual explanations showing which regions contributed to the prediction.
"""
import torch
import torch.nn as nn
import numpy as np
import cv2
from PIL import Image
from typing import Optional, Union, List, Tuple
from pathlib import Path
import base64
from io import BytesIO

# Always available - pure PyTorch implementation
GRADCAM_AVAILABLE = True


class GradCAM:
    """
    Pure PyTorch GradCAM implementation using forward/backward hooks.
    No external packages required.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._hooks.append(self.target_layer.register_forward_hook(forward_hook))
        self._hooks.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    def __call__(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        """
        Generate GradCAM heatmap.

        Args:
            input_tensor: Input tensor [1, C, H, W]
            target_class: Class index to visualize (default: predicted class)

        Returns:
            heatmap: Grayscale heatmap [H, W] normalized to [0, 1]
        """
        self.model.eval()
        input_tensor = input_tensor.clone().requires_grad_(True)

        # Forward pass
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # Backward pass
        self.model.zero_grad()
        score = output[0, target_class]
        score.backward()

        # Compute GradCAM
        gradients = self.gradients  # [1, C, H, W]
        activations = self.activations  # [1, C, H, W]

        if gradients is None or activations is None:
            # Fallback: return uniform heatmap
            h = input_tensor.shape[2]
            w = input_tensor.shape[3]
            return np.ones((h, w), dtype=np.float32) * 0.5

        # Global average pooling of gradients → weights
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # Weighted combination of activation maps
        cam = (weights * activations).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = torch.relu(cam)  # only positive influence

        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam


def _find_last_conv_layer(model: nn.Module) -> Optional[nn.Module]:
    """Find the last Conv2d layer in the model."""
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv


def _find_target_layer(model: nn.Module) -> Optional[nn.Module]:
    """Find the best target layer for GradCAM in EfficientNet structure."""
    # EfficientNet-B4 specific: try conv_head first
    if hasattr(model, 'backbone'):
        backbone = model.backbone
        if hasattr(backbone, 'conv_head'):
            return backbone.conv_head
        if hasattr(backbone, 'blocks') and len(backbone.blocks) > 0:
            # Last block's last conv
            last_block = backbone.blocks[-1]
            conv = _find_last_conv_layer(last_block)
            if conv is not None:
                return conv
        # Fallback: last conv in backbone
        conv = _find_last_conv_layer(backbone)
        if conv is not None:
            return conv

    # General fallback
    return _find_last_conv_layer(model)


def overlay_heatmap_on_image(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET
) -> np.ndarray:
    """
    Overlay a heatmap on an image.

    Args:
        image: RGB image as numpy array [H, W, 3], values 0-255 or 0-1
        heatmap: Grayscale heatmap [H, W], values in [0, 1]
        alpha: Transparency of overlay (0=image only, 1=heatmap only)
        colormap: OpenCV colormap

    Returns:
        Visualization as uint8 RGB numpy array [H, W, 3]
    """
    # Normalize image to uint8
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)

    # Resize heatmap to match image
    if heatmap.shape[:2] != image.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

    # Apply colormap to heatmap
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Blend
    result = (image.astype(np.float32) * (1 - alpha) + heatmap_rgb.astype(np.float32) * alpha).astype(np.uint8)
    return result


class DeepfakeExplainer:
    """
    Visual explanation generator for deepfake detection using pure PyTorch GradCAM.
    No external grad-cam package required.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layers: Optional[List[nn.Module]] = None,
        device: Optional[str] = None,
        cam_method: str = 'gradcam'
    ):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.model.eval()

        # Find target layer
        if target_layers and len(target_layers) > 0:
            target_layer = target_layers[0]
        else:
            target_layer = _find_target_layer(model)

        if target_layer is None:
            raise ValueError("Could not find a convolutional layer in the model for GradCAM.")

        self.cam = GradCAM(model=self.model, target_layer=target_layer)

    def generate_heatmap(
        self,
        image: Union[torch.Tensor, np.ndarray, Image.Image],
        target_class: Optional[int] = None,
        **kwargs
    ) -> np.ndarray:
        """Generate GradCAM heatmap for an image."""
        input_tensor = self._prepare_input(image)
        return self.cam(input_tensor, target_class=target_class)

    def overlay_heatmap(
        self,
        image: Union[np.ndarray, Image.Image],
        heatmap: np.ndarray,
        colormap: int = cv2.COLORMAP_JET,
        alpha: float = 0.5
    ) -> np.ndarray:
        """Overlay heatmap on original image."""
        if isinstance(image, Image.Image):
            image = np.array(image)
        return overlay_heatmap_on_image(image, heatmap, alpha=alpha, colormap=colormap)

    def explain(
        self,
        image: Union[torch.Tensor, np.ndarray, Image.Image, str],
        original_image: Optional[Union[np.ndarray, Image.Image]] = None,
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """
        Generate complete explanation for an image.

        Returns:
            heatmap: Grayscale heatmap
            visualization: Overlay visualization
            info: Dictionary with prediction info
        """
        # Load image if path
        if isinstance(image, str):
            original_image = Image.open(image).convert('RGB')
            image = self._preprocess_image(original_image)

        # Generate heatmap
        heatmap = self.generate_heatmap(image, target_class)

        # Get prediction info
        input_tensor = self._prepare_input(image)
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1)
            pred_class = logits.argmax(dim=1).item()
            confidence = probs[0, pred_class].item()

        info = {
            'predicted_class': pred_class,
            'confidence': confidence,
            'is_deepfake': pred_class == 1,
            'deepfake_probability': probs[0, 1].item(),
            'real_probability': probs[0, 0].item()
        }

        # Create visualization
        if original_image is not None:
            if isinstance(original_image, Image.Image):
                vis_img = np.array(original_image)
            else:
                vis_img = original_image
        elif isinstance(image, torch.Tensor):
            vis_img = self._tensor_to_image(image)
            vis_img = (vis_img * 255).astype(np.uint8)
        else:
            vis_img = np.array(image) if isinstance(image, Image.Image) else image

        visualization = overlay_heatmap_on_image(vis_img, heatmap)
        return heatmap, visualization, info

    def explain_to_base64(
        self,
        image: Union[torch.Tensor, np.ndarray, Image.Image, str],
        original_image: Optional[Union[np.ndarray, Image.Image]] = None,
        target_class: Optional[int] = None
    ) -> Tuple[str, dict]:
        """Generate explanation and return as base64 encoded image."""
        heatmap, visualization, info = self.explain(image, original_image, target_class)

        img_pil = Image.fromarray(visualization)
        buffer = BytesIO()
        img_pil.save(buffer, format='PNG')
        base64_str = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return f"data:image/png;base64,{base64_str}", info

    def _prepare_input(self, image: Union[torch.Tensor, np.ndarray, Image.Image]) -> torch.Tensor:
        """Prepare image for model input."""
        if isinstance(image, torch.Tensor):
            if image.dim() == 3:
                image = image.unsqueeze(0)
            return image.to(self.device)

        if isinstance(image, Image.Image):
            image = np.array(image)

        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0

        if image.ndim == 3 and image.shape[-1] == 3:
            image = np.transpose(image, (2, 0, 1))

        tensor = torch.from_numpy(image).float()
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)

        return tensor.to(self.device)

    def _preprocess_image(self, image: Image.Image, size: int = 380) -> torch.Tensor:
        """Preprocess PIL image for model."""
        image = image.resize((size, size), Image.BILINEAR)
        img_np = np.array(image).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_np = (img_np - mean) / std
        tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).float()
        return tensor

    def _tensor_to_image(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert tensor back to displayable image."""
        if tensor.dim() == 4:
            tensor = tensor[0]
        img = tensor.cpu().numpy()
        img = np.transpose(img, (1, 2, 0))
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = img * std + mean
        return np.clip(img, 0, 1)


def create_explainer(
    model: nn.Module,
    device: Optional[str] = None,
    method: str = 'gradcam'
) -> Optional['DeepfakeExplainer']:
    """Factory function to create an explainer."""
    try:
        return DeepfakeExplainer(model=model, device=device, cam_method=method)
    except Exception as e:
        print(f"Warning: Could not create GradCAM explainer: {e}")
        return None


def generate_heatmap_simple(
    model: nn.Module,
    image_path: str,
    device: Optional[str] = None
) -> Optional[str]:
    """Simple function to generate heatmap as base64."""
    explainer = create_explainer(model, device)
    if explainer is None:
        return None
    base64_img, _ = explainer.explain_to_base64(image_path)
    return base64_img
