import torch
import torch.nn as nn

class SRCNN(nn.Module):
    def __init__(self):
        super(SRCNN, self).__init__()
        # Layer 1: Patch extraction and representation (f1 = 9, n1 = 64)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=9, padding=4)
        # Layer 2: Non-linear mapping (f2 = 5, n2 = 32)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=5, padding=2)
        # Layer 3: Reconstruction (f3 = 5, n3 = 3)
        self.conv3 = nn.Conv2d(32, 3, kernel_size=5, padding=2)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        # SRCNN takes an already upscaled (Bicubic) image and refines it
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x