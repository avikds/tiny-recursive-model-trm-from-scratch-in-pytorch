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

# Step 3 - Attention
import math


class Attention(nn.Module):
    """
    Bias-free multi-head self-attention without an attention mask.

    Input shape:  (B, L, d)
    Output shape: (B, L, d)
    """

    def __init__(self, d, n_heads):
        super().__init__()

        # Store the number of attention heads.
        self.n_heads = n_heads

        # Calculate the dimension assigned to each attention head.
        self.head_dim = d // n_heads

        # Ensure the embedding dimension is divisible by the number of heads.
        if d % n_heads != 0:
            raise ValueError("d must be divisible by n_heads.")

        # Project the input into queries, keys, and values.
        self.qkv = nn.Linear(d, 3 * d, bias=False)

        # Project the concatenated attention heads back to dimension d.
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        """
        Apply multi-head self-attention to the input sequence.

        Args:
            x (torch.Tensor): Input tensor of shape (B, L, d).

        Returns:
            torch.Tensor: Attention output of shape (B, L, d).
        """
        B, L, d = x.shape

        # Project the input into queries, keys, and values.
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        # Split each projection into multiple attention heads.
        # Shape: (B, L, n_heads, head_dim)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        # Calculate scaled attention scores.
        # Shape: (B, n_heads, L, L)
        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        # Normalize attention scores using softmax.
        attn_weights = torch.softmax(scores, dim=-1)

        # Compute the weighted sum of the value vectors.
        # Shape: (B, n_heads, L, head_dim)
        out = torch.matmul(attn_weights, v)

        # Concatenate all attention heads.
        # Shape: (B, L, d)
        out = out.transpose(1, 2).contiguous().view(B, L, d)

        # Apply the final output projection.
        return self.proj(out)

# Step 4 - Block
class Block(nn.Module):
    """
    One layer of the Tiny Recursive Model network.

    Performs sequence mixing followed by a SwiGLU feed-forward
    transformation. Both operations use residual connections
    followed by RMS normalisation.

    Sequence mixing can be performed using either:
        - Multi-head self-attention across sequence positions.
        - A SwiGLU MLP operating along the sequence dimension.
    """

    def __init__(self, d, seq_len, attention=False, n_heads=4, expansion=4):
        super().__init__()

        # Store whether self-attention is used for sequence mixing.
        self.attention = attention

        # Create the sequence mixer.
        if self.attention:
            # Use multi-head self-attention across sequence positions.
            self.mixer = Attention(d, n_heads)
        else:
            # Use a SwiGLU MLP that operates along the sequence axis.
            self.mixer = SwiGLU(seq_len, expansion * seq_len)

        # Create the feature-wise SwiGLU feed-forward layer.
        self.mlp = SwiGLU(d, expansion * d)

    def forward(self, h):
        """
        Apply sequence mixing and feature mixing with residual connections.

        Args:
            h (torch.Tensor): Input tensor of shape (B, L, d),
                              where L is the sequence length.

        Returns:
            torch.Tensor: Output tensor of shape (B, L, d).
        """

        # First residual transformation: sequence mixing.
        if self.attention:
            # Self-attention operates directly on (B, L, d).
            mixed = self.mixer(h)
        else:
            # Move the sequence dimension to the last axis.
            # Shape: (B, d, L)
            h_transposed = h.transpose(-1, -2)

            # Apply the SwiGLU mixer along the sequence dimension.
            mixed = self.mixer(h_transposed)

            # Restore the original shape: (B, L, d).
            mixed = mixed.transpose(-1, -2)

        # Add the sequence-mixing result through a residual connection.
        h = rms_norm(h + mixed)

        # Second residual transformation: feature-wise mixing.
        mlp_out = self.mlp(h)

        # Add the feed-forward result and apply RMS normalisation.
        h = rms_norm(h + mlp_out)

        return h

# Step 5 - TinyNet
class TinyNet(nn.Module):
    """
    Complete Tiny Recursive Model network consisting of stacked blocks.

    Each block has its own independent parameters and is applied
    sequentially to the input.

    Input shape:  (B, L, d)
    Output shape: (B, L, d)
    """

    def __init__(self, d, seq_len, n_layers=2, attention=False, n_heads=4, expansion=4):
        super().__init__()

        # Create n_layers independent Block instances.
        self.layers = nn.ModuleList([
            Block(
                d=d,
                seq_len=seq_len,
                attention=attention,
                n_heads=n_heads,
                expansion=expansion
            )
            for _ in range(n_layers)
        ])

    def forward(self, h):
        """
        Apply all network blocks sequentially.

        Args:
            h (torch.Tensor): Input tensor of shape (B, L, d).

        Returns:
            torch.Tensor: Output tensor of shape (B, L, d).
        """
        # Pass the input through each block in sequence.
        for layer in self.layers:
            h = layer(h)

        return h

