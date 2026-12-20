"""Reusable PyTorch neural network architectures for MNIST digit recognition."""

import torch.nn as nn


class ModelD(nn.Module):
    """Selected production MLP architecture: 784 -> 256 -> 128 -> 10."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        """Run a forward pass returning 10 raw class logits."""
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)
