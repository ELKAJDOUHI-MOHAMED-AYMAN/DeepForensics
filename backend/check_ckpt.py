"""Quick script to check checkpoint contents"""
import torch

ckpt = torch.load('checkpoints/cnn_detector_v4_best.pth', map_location='cpu', weights_only=False)
print('Keys:', list(ckpt.keys()))
print('Config:', ckpt.get('model_config', 'N/A'))
print('Metrics:', ckpt.get('metrics', 'N/A'))
print('Epoch:', ckpt.get('epoch', 'N/A'))
