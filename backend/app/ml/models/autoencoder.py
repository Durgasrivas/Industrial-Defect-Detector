"""
PyTorch Convolutional Autoencoder for unsupervised anomaly detection.
Learns to reconstruct normal surface textures/objects; anomalies yield high reconstruction error.
"""
from pathlib import Path
from typing import Dict, Any
import torch
import torch.nn as nn
from backend.app.ml.base import BaseAnomalyDetector

class ConvEncoder(nn.Module):
    def __init__(self, in_channels: int = 3, latent_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),  # 256 -> 128
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),           # 128 -> 64
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),          # 64 -> 32
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),         # 32 -> 16
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv2d(256, latent_dim, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(latent_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class ConvDecoder(nn.Module):
    def __init__(self, latent_dim: int = 128, out_channels: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, 256, kernel_size=4, stride=2, padding=1), # 8 -> 16
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),        # 16 -> 32
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),         # 32 -> 64
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),          # 64 -> 128
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(32, out_channels, kernel_size=4, stride=2, padding=1),# 128 -> 256
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)

class ConvAutoencoder(nn.Module):
    def __init__(self, in_channels: int = 3, latent_dim: int = 128):
        super().__init__()
        self.encoder = ConvEncoder(in_channels=in_channels, latent_dim=latent_dim)
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

class AutoencoderAnomalyDetector(BaseAnomalyDetector):
    """
    Detector wrapper managing Autoencoder model weights and anomaly map computation.
    """
    def __init__(self, category: str, device: str = "cpu", threshold: float = 0.5):
        super().__init__(category=category, device=device)
        self.model = ConvAutoencoder().to(device)
        self.threshold = threshold

    def load_weights(self, weights_path: Path) -> None:
        if not weights_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {weights_path}")
        
        state_dict = torch.load(weights_path, map_location=self.device)
        # Support both direct state_dict or wrapped dict with 'model_state_dict'
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
            
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.weights_path = weights_path
        self._is_loaded = True

    def predict(self, input_tensor: torch.Tensor) -> Dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError(
                f"Autoencoder for category '{self.category}' has no loaded weights. "
                f"Please place your trained artifact in backend/weights/autoencoder/{self.category}.pth"
            )
        
        self.model.eval()
        with torch.no_grad():
            reconstruction = self.model(input_tensor)
            # Pixel-wise Mean Squared Error
            pixel_error = torch.mean((input_tensor - reconstruction) ** 2, dim=1, keepdim=True)
            anomaly_score = float(pixel_error.max().item())
            is_defective = anomaly_score > self.threshold

        return {
            "anomaly_score": anomaly_score,
            "is_defective": is_defective,
            "threshold": self.threshold,
            "anomaly_map": pixel_error.squeeze().cpu().numpy(),
            "reconstruction": reconstruction.squeeze().permute(1, 2, 0).cpu().numpy(),
        }
