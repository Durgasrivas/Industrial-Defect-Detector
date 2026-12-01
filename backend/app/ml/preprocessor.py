"""
Image preprocessing pipelines for PyTorch defect detection models.
"""
from typing import Tuple
from PIL import Image
import torch
from torchvision import transforms

# Standard ImageNet normalization used by PyTorch visual backbones
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_transforms(image_size: int = 256, crop_size: int = 256) -> transforms.Compose:
    """Returns standard preprocessing transform for evaluation."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def get_autoencoder_transforms(image_size: int = 256) -> transforms.Compose:
    """Returns preprocessing transform for Autoencoders (scaled to [0, 1])."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])

def preprocess_image(
    image: Image.Image,
    model_type: str = "patchcore",
    image_size: int = 256,
    device: str = "cpu"
) -> torch.Tensor:
    """
    Preprocess PIL image into a batch tensor ready for model inference.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    if model_type == "autoencoder":
        transform = get_autoencoder_transforms(image_size=image_size)
    else:
        transform = get_transforms(image_size=image_size)
        
    tensor = transform(image).unsqueeze(0).to(device)
    return tensor
