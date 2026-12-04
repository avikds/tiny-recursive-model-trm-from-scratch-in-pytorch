"""
Tiny Recursive Model (TRM) from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - rms_norm
import torch

def rms_norm(x, eps=1e-5):
    """
    Apply root-mean-square normalization over the last dimension.

    Args:
        x (torch.Tensor): Input tensor of any shape.
        eps (float): Small constant added inside the square root
                     for numerical stability.

    Returns:
        torch.Tensor: Normalized tensor with the same shape as x.
    """
    # Calculate the mean of squared values along the last dimension.
    mean_square = x.pow(2).mean(dim=-1, keepdim=True)

    # Normalize using the root-mean-square, with eps inside the square root.
    return x / torch.sqrt(mean_square + eps)

