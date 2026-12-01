"""
Base class for unsupervised anomaly detection models.
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional
import torch

class BaseAnomalyDetector(ABC):
    """
    Abstract base class for all defect detection architectures.
    Ensures consistent interface across Autoencoder and PatchCore models.
    """
    def __init__(self, category: str, device: str = "cpu"):
        self.category = category
        self.device = device
        self._is_loaded = False
        self.weights_path: Optional[Path] = None

    @property
    def is_loaded(self) -> bool:
        """Returns True if trained model weights have been integrated and loaded."""
        return self._is_loaded

    @abstractmethod
    def load_weights(self, weights_path: Path) -> None:
        """
        Loads actual trained model weights from the specified path.
        Must set self._is_loaded = True upon successful validation and weight loading.
        """
        pass

    @abstractmethod
    def predict(self, input_tensor: torch.Tensor) -> Dict[str, Any]:
        """
        Performs anomaly inference on a preprocessed input tensor.
        Raises RuntimeError if model weights are not loaded.
        """
        pass
