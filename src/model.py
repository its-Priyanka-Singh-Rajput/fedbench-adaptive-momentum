"""
model.py
--------
A small convolutional neural network used as the shared global model for all
federated-learning aggregators in this benchmark.

Kept deliberately tiny (2 conv blocks + 2 FC layers, ~137k params) so that a
full benchmark run (4 aggregators x N rounds x N clients, all on CPU) finishes
in a few minutes rather than hours. This is a *capacity* trade-off documented
in README.md / docs/PAPER.md — it is not intended to reach state-of-the-art
CIFAR-10 accuracy, only to expose relative differences between aggregation
strategies under non-IID data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """A small CNN for 3x32x32 (CIFAR-10-shaped) images, 10-way classification.

    Architecture:
        Conv(3->16, 3x3) -> ReLU -> MaxPool(2)   : 32x32 -> 16x16
        Conv(16->32, 3x3) -> ReLU -> MaxPool(2)  : 16x16 -> 8x8
        Flatten -> FC(32*8*8 -> 64) -> ReLU -> FC(64 -> num_classes)
    """

    def __init__(self, num_classes: int = 10, in_channels: int = 3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 8 * 8, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


if __name__ == "__main__":
    m = SmallCNN()
    dummy = torch.randn(4, 3, 32, 32)
    out = m(dummy)
    print("Output shape:", out.shape)
    print("Total parameters:", m.num_parameters())
