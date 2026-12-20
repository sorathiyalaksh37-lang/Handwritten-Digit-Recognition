"""Reusable inference pipeline for the selected MNIST ModelD."""

from pathlib import Path
from typing import Dict, List, Tuple, Union

import torch

from src.models import ModelD

DEFAULT_CHECKPOINT_PATH = Path("models/phase6_model_D_best.pth")


def load_model(checkpoint_path: Union[str, Path] = DEFAULT_CHECKPOINT_PATH) -> ModelD:
    """Load ModelD weights from a checkpoint onto CPU in evaluation mode."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload

    model = ModelD()
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def predict_digit(model: ModelD, image_tensor: torch.Tensor) -> Tuple[int, float, List[float]]:
    """Predict digit class, confidence, and 10 class probabilities for a [1, 1, 28, 28] tensor."""
    if image_tensor.shape != torch.Size([1, 1, 28, 28]):
        raise ValueError(f"Expected image_tensor shape (1, 1, 28, 28), got {tuple(image_tensor.shape)}")

    flattened = image_tensor.reshape(1, 784)
    with torch.no_grad():
        logits = model(flattened)
        probs = torch.softmax(logits, dim=1)

    prob_list = probs.squeeze(0).tolist()
    predicted_digit = int(torch.argmax(probs, dim=1).item())
    confidence = float(prob_list[predicted_digit])
    return predicted_digit, confidence, prob_list
