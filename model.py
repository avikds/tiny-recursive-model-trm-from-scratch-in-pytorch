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

# Step 2 - SwiGLU
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """
    Bias-free feed-forward network with a SwiGLU gated activation.

    The input is projected into two hidden representations:
    a gate and a value. SiLU is applied to the gate, and the
    result is multiplied element-wise with the value before
    being projected back to the input dimension.
    """

    def __init__(self, d_in, d_hidden):
        super().__init__()

        # Project the input into two hidden representations:
        # the gate and the value.
        self.up = nn.Linear(d_in, 2 * d_hidden, bias=False)

        # Project the gated hidden representation back to d_in.
        self.down = nn.Linear(d_hidden, d_in, bias=False)

    def forward(self, x):
        """
        Apply the SwiGLU transformation.

        Args:
            x (torch.Tensor): Input tensor whose last dimension is d_in.

        Returns:
            torch.Tensor: Output tensor with the same shape as x.
        """
        # Split the projected tensor into gate and value components.
        gate, value = self.up(x).chunk(2, dim=-1)

        # Apply SiLU to the gate and multiply element-wise by the value.
        hidden = F.silu(gate) * value

        # Project the hidden representation back to the input dimension.
        return self.down(hidden)

