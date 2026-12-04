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

# Step 6 - TRM
class TRM(nn.Module):
    """
    Tiny Recursive Model (TRM).

    Maintains an embedded input question (x), an answer representation (y),
    and a latent representation (z).

    The model provides separate update rules for the latent and answer
    representations, along with token prediction and halting heads.
    """

    def __init__(
        self,
        n_tokens,
        d,
        seq_len,
        n_layers=2,
        attention=False,
        n_heads=4,
        separate=False,
        expansion=4
    ):
        super().__init__()

        # Store the number of cells in each puzzle.
        self.seq_len = seq_len

        # Convert token IDs into d-dimensional embeddings.
        self.embed = nn.Embedding(n_tokens, d)

        # Add learnable positional embeddings when using self-attention.
        if attention:
            self.pos = nn.Parameter(
                0.02 * torch.randn(seq_len, d)
            )
        else:
            self.pos = None

        # Create the network used for latent and answer updates.
        self.net = TinyNet(
            d,
            seq_len,
            n_layers,
            attention,
            n_heads,
            expansion
        )

        # Optionally create a separate network for answer updates.
        self.net_y = (
            TinyNet(
                d,
                seq_len,
                n_layers,
                attention,
                n_heads,
                expansion
            )
            if separate else None
        )

        # Project the final answer representation into token logits.
        self.output_head = nn.Linear(d, n_tokens, bias=False)

        # Predict the halting probability from the answer representation.
        self.q_head = nn.Linear(d, 1)

        # Initialize the halting head with zero weights and bias -5.0.
        nn.init.zeros_(self.q_head.weight)
        nn.init.constant_(self.q_head.bias, -5.0)

        # Register the initial answer and latent vectors as model buffers.
        # These are not trainable parameters but move with the model.
        self.register_buffer("y_init", torch.randn(d))
        self.register_buffer("z_init", torch.randn(d))

    def input_embedding(self, tokens):
        """
        Convert input token IDs into embedded representations.

        Args:
            tokens (torch.Tensor): Integer token IDs of shape (B, L).

        Returns:
            torch.Tensor: Embedded input of shape (B, L, d).
        """
        # Generate token embeddings.
        x = self.embed(tokens)

        # Add positional embeddings when they are available.
        if self.pos is not None:
            x = x + self.pos.unsqueeze(0)

        return x

    def init_carry(self, batch_size):
        """
        Initialize the answer (y) and latent (z) representations.

        Each initial vector is repeated across the batch and sequence
        dimensions. Cloning ensures that the returned tensors own
        independent memory.

        Args:
            batch_size (int): Number of puzzles in the batch.

        Returns:
            tuple: (y, z), each of shape (batch_size, seq_len, d).
        """
        # Repeat the initial answer vector across the batch and cells.
        y = self.y_init.view(1, 1, -1).expand(
            batch_size, self.seq_len, -1
        ).clone()

        # Repeat the initial latent vector across the batch and cells.
        z = self.z_init.view(1, 1, -1).expand(
            batch_size, self.seq_len, -1
        ).clone()

        return y, z

    def update_z(self, x, y, z):
        """
        Update the latent representation using the embedded question,
        current answer, and current latent state.

        Args:
            x (torch.Tensor): Embedded question of shape (B, L, d).
            y (torch.Tensor): Current answer of shape (B, L, d).
            z (torch.Tensor): Current latent state of shape (B, L, d).

        Returns:
            torch.Tensor: Updated latent representation.
        """
        return self.net(x + y + z)

    def update_y(self, y, z):
        """
        Update the answer representation using the current answer
        and latent state.

        Uses a separate network when separate=True; otherwise,
        reuses the shared network.

        Args:
            y (torch.Tensor): Current answer of shape (B, L, d).
            z (torch.Tensor): Current latent state of shape (B, L, d).

        Returns:
            torch.Tensor: Updated answer representation.
        """
        net = self.net_y if self.net_y is not None else self.net

        return net(y + z)

    def heads(self, y):
        """
        Generate token prediction logits and halting logits.

        Args:
            y (torch.Tensor): Answer representation of shape (B, L, d).

        Returns:
            tuple:
                logits (torch.Tensor): Shape (B, L, n_tokens).
                q (torch.Tensor): Shape (B,).
        """
        # Generate token prediction logits for every puzzle cell.
        logits = self.output_head(y)

        # Average the answer representation across sequence positions.
        pooled = y.mean(dim=1)

        # Generate one halting logit per puzzle.
        q = self.q_head(pooled).squeeze(-1)

        return logits, q

# Step 7 - latent_recursion
def latent_recursion(model, x, y, z, n=6):
    """
    Perform one full recursion of the Tiny Recursive Model.

    Update the latent representation n times, followed by
    a single update of the answer representation.

    Args:
        model: An object implementing update_z(x, y, z)
               and update_y(y, z).
        x (torch.Tensor): Embedded input question.
        y (torch.Tensor): Current answer representation.
        z (torch.Tensor): Current latent representation.
        n (int): Number of latent updates.

    Returns:
        tuple: Updated answer and latent representations (y, z).
    """
    # Perform n successive updates of the latent representation.
    for _ in range(n):
        z = model.update_z(x, y, z)

    # Update the answer once using the final latent representation.
    y = model.update_y(y, z)

    return y, z

# Step 8 - deep_recursion
def deep_recursion(model, x, y, z, n=6, T=3, one_step_grad=False):
    """
    Perform T complete recursion processes, tracking gradients only
    through the final recursion process.

    The first T - 1 recursion processes run without gradients.
    The final recursion process runs with gradients enabled.

    When one_step_grad=True, only the final latent update and the
    answer update of the last recursion process track gradients.

    Args:
        model: TRM model implementing update_z(), update_y(), and heads().
        x (torch.Tensor): Embedded question of shape (B, L, d).
        y (torch.Tensor): Initial answer representation.
        z (torch.Tensor): Initial latent representation.
        n (int): Number of latent updates per recursion process.
        T (int): Total number of recursion processes.
        one_step_grad (bool): Whether to track gradients through only
                              the final latent update and answer update.

    Returns:
        tuple:
            ((y, z), logits, q):
                y: Detached final answer representation.
                z: Detached final latent representation.
                logits: Token prediction logits with gradients.
                q: Halting logits with gradients.
    """
    # Detach the incoming states to prevent gradients from
    # propagating into previous supervision steps.
    y = y.detach()
    z = z.detach()

    # Run the first T - 1 recursion processes without gradients.
    for _ in range(T - 1):
        with torch.no_grad():
            y, z = latent_recursion(model, x, y, z, n)

    # Perform the final recursion process.
    if one_step_grad:
        # Run the first n - 1 latent updates without gradients.
        with torch.no_grad():
            for _ in range(n - 1):
                z = model.update_z(x, y, z)

        # Track gradients through the final latent update.
        z = model.update_z(x, y, z)

        # Track gradients through the answer update.
        y = model.update_y(y, z)

    else:
        # Track gradients through all n latent updates
        # and the answer update in the final recursion.
        y, z = latent_recursion(model, x, y, z, n)

    # Generate token prediction logits and halting logits.
    logits, q = model.heads(y)

    # Return detached states for the next supervision step,
    # while preserving gradients in logits and q.
    return (y.detach(), z.detach()), logits, q

# Step 9 - effective_depth
def effective_depth(T, n, n_layers, N_sup=1, one_step_grad=False):
    """
    Calculate the effective computational depth of the TRM.

    Args:
        T (int): Number of recursion processes per supervision step.
        n (int): Number of latent updates per recursion process.
        n_layers (int): Number of layers in the TinyNet.
        N_sup (int): Number of supervision steps.
        one_step_grad (bool): Whether gradients are tracked only
                              through the final two network evaluations.

    Returns:
        dict: Four integer values:
            evaluations: Total network evaluations per supervision step.
            with_gradient: Network evaluations tracked by backpropagation.
            per_step: Effective network layers per supervision step.
            total: Effective network layers across all supervision steps.
    """

    # Each recursion process performs n latent updates and one answer update.
    evaluations = T * (n + 1)

    # Calculate the number of network evaluations with gradients.
    with_gradient = 2 if one_step_grad else n + 1

    # Calculate the effective network depth per supervision step.
    per_step = evaluations * n_layers

    # Calculate the total effective depth across supervision steps.
    total = per_step * N_sup

    return {
        "evaluations": evaluations,
        "with_gradient": with_gradient,
        "per_step": per_step,
        "total": total
    }

# Step 10 - trm_loss
def trm_loss(logits, q, y_true):
    """
    Calculate the TRM loss for one supervision step.

    The total loss is the sum of:
        1. Token-level cross-entropy loss.
        2. Binary cross-entropy loss for the halting prediction.

    Args:
        logits (torch.Tensor): Predicted token logits of shape (B, L, n_tokens).
        q (torch.Tensor): Halting logits of shape (B,).
        y_true (torch.Tensor): Correct token IDs of shape (B, L).

    Returns:
        tuple:
            loss (torch.Tensor): Scalar total loss.
            solved (torch.Tensor): Boolean tensor of shape (B,),
                                   indicating whether each entire grid
                                   is predicted correctly.
    """

    # Calculate cross-entropy loss over all puzzle cells.
    answer_loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y_true.reshape(-1)
    )

    # Check whether every cell in each predicted grid is correct.
    predictions = logits.argmax(dim=-1)
    solved = (predictions == y_true).all(dim=-1)

    # Convert the boolean solved flags into the Q-head's data type.
    solved_targets = solved.to(dtype=q.dtype)

    # Calculate the halting loss directly from the Q-head logits.
    halting_loss = F.binary_cross_entropy_with_logits(
        q,
        solved_targets
    )

    # Combine the answer and halting losses.
    loss = answer_loss + halting_loss

    return loss, solved

# Step 11 - EMA
import copy


class EMA:
    """
    Exponential Moving Average of a model's parameters.

    Maintains a smoothed copy of the model parameters using:

        shadow = decay * shadow + (1 - decay) * parameter

    The original model remains unchanged when retrieving the
    averaged model.
    """

    def __init__(self, model, decay=0.999):
        """
        Initialize the EMA shadow parameters.

        Args:
            model (nn.Module): Model whose parameters are tracked.
            decay (float): EMA decay factor, defaulting to 0.999.
        """
        self.decay = decay

        # Create detached copies of all model parameters.
        # Each shadow parameter owns independent memory.
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
        }

    @torch.no_grad()
    def update(self, model):
        """
        Update the EMA shadow parameters using the current model weights.

        Args:
            model (nn.Module): Model containing the latest parameters.
        """
        for name, param in model.named_parameters():
            # Update the moving average in place.
            self.shadow[name].mul_(self.decay).add_(
                param.detach(),
                alpha=1.0 - self.decay
            )

    @torch.no_grad()
    def averaged(self, model):
        """
        Return a deep copy of the model with EMA parameters.

        The original model and its parameters remain unchanged.

        Args:
            model (nn.Module): Model to copy.

        Returns:
            nn.Module: Deep-copied model containing averaged parameters.
        """
        # Create an independent copy of the original model.
        averaged_model = copy.deepcopy(model)

        # Replace the copied model's parameters with EMA averages.
        for name, param in averaged_model.named_parameters():
            param.copy_(self.shadow[name])

        return averaged_model

# Step 12 - train_step
def train_step(
    model,
    opt,
    tokens,
    y_true,
    N_sup=16,
    n=6,
    T=3,
    ema=None,
    one_step_grad=False,
    halt=True
):
    """
    Perform deep supervision on one mini-batch.

    Each supervision step performs a recursive forward pass,
    calculates the TRM loss, and takes one optimizer step.
    The detached answer and latent representations are carried
    forward between supervision steps.

    Args:
        model (TRM): Tiny Recursive Model.
        opt: Optimizer used to update model parameters.
        tokens (torch.Tensor): Input puzzle token IDs of shape (B, L).
        y_true (torch.Tensor): Target solution tokens of shape (B, L).
        N_sup (int): Maximum number of supervision steps.
        n (int): Number of latent updates per recursion process.
        T (int): Number of recursion processes per supervision step.
        ema (EMA, optional): Exponential moving average tracker.
        one_step_grad (bool): Whether to track gradients only through
                              the final latent update and answer update.
        halt (bool): Whether to remove puzzles predicted as solved.

    Returns:
        dict: Contains:
            losses: List of scalar losses, one per supervision step.
            batch_sizes: Number of puzzles processed at each step.
    """

    # Initialize the answer and latent representations for the batch.
    y, z = model.init_carry(len(tokens))

    # Store the loss and batch size for every supervision step.
    losses = []
    batch_sizes = []

    # Perform up to N_sup deep supervision steps.
    for _ in range(N_sup):

        # Stop if no puzzles remain in the batch.
        if len(tokens) == 0:
            break

        # Record the number of puzzles processed in this step.
        batch_sizes.append(len(tokens))

        # Recompute input embeddings because the embedding weights
        # may have changed after the previous optimizer update.
        x = model.input_embedding(tokens)

        # Perform deep recursion and obtain updated carry states,
        # token prediction logits, and halting logits.
        (y, z), logits, q = deep_recursion(
            model,
            x,
            y,
            z,
            n=n,
            T=T,
            one_step_grad=one_step_grad
        )

        # Calculate the combined answer and halting losses.
        loss, solved = trm_loss(logits, q, y_true)

        # Perform one optimizer update for this supervision step.
        opt.zero_grad()
        loss.backward()
        opt.step()

        # Update the exponential moving average when provided.
        if ema is not None:
            ema.update(model)

        # Record the scalar loss for this supervision step.
        losses.append(loss.item())

        # Remove puzzles that the halting head predicts as solved.
        if halt:
            # Keep puzzles whose halting logit is non-positive.
            keep = q.detach() <= 0

            # Stop when every remaining puzzle is predicted as solved.
            if not keep.any():
                break

            # Filter the input puzzles and their target solutions.
            tokens = tokens[keep]
            y_true = y_true[keep]

            # Carry forward only the corresponding answer and latent states.
            y = y[keep]
            z = z[keep]

    return {
        "losses": losses,
        "batch_sizes": batch_sizes
    }

# Step 13 - predict
def predict(model, tokens, N_sup=16, n=6, T=3):
    """
    Run the TRM model for N_sup supervision steps without gradients
    or early halting.

    Record the predicted puzzle grid and halting logit after
    every supervision step.

    Args:
        model (TRM): Trained Tiny Recursive Model.
        tokens (torch.Tensor): Input token IDs of shape (B, L).
        N_sup (int): Number of supervision steps.
        n (int): Number of latent updates per recursion process.
        T (int): Number of recursion processes per supervision step.

    Returns:
        tuple:
            answers (torch.Tensor): Predicted grids of shape
                                    (N_sup, B, L), with dtype torch.int64.
            q_values (torch.Tensor): Halting logits of shape (N_sup, B).
    """

    # Disable gradient computation throughout inference.
    with torch.no_grad():

        # Compute input embeddings once before the supervision loop.
        x = model.input_embedding(tokens)

        # Initialize answer and latent representations.
        y, z = model.init_carry(len(tokens))

        # Store predictions and halting logits from every step.
        answers = []
        q_values = []

        # Run all supervision steps without early halting.
        for _ in range(N_sup):

            # Perform one complete deep recursion process.
            (y, z), logits, q = deep_recursion(
                model,
                x,
                y,
                z,
                n=n,
                T=T
            )

            # Record the predicted token for every puzzle cell.
            answers.append(logits.argmax(dim=-1))

            # Record the halting logit for every puzzle.
            q_values.append(q)

        # Stack predictions and halting logits across supervision steps.
        answers = torch.stack(answers, dim=0)
        q_values = torch.stack(q_values, dim=0)

    return answers, q_values

# Step 14 - train_trm
def train_trm(
    model,
    puzzles,
    solutions,
    n_batches,
    batch_size=32,
    lr=1e-4,
    weight_decay=1.0,
    ema_decay=0.999,
    N_sup=16,
    n=6,
    T=3,
    one_step_grad=False,
    seed=0
):
    """
    Train the Tiny Recursive Model using AdamW, EMA, and deep supervision.

    Mini-batches are sampled randomly with a seeded generator.
    Each mini-batch is processed through the train_step function,
    which performs the deep supervision and optimizer updates.

    Args:
        model (TRM): Tiny Recursive Model to train.
        puzzles (torch.Tensor): Input Sudoku puzzles.
        solutions (torch.Tensor): Corresponding target solutions.
        n_batches (int): Number of mini-batches to train on.
        batch_size (int): Number of puzzles per mini-batch.
        lr (float): Learning rate for AdamW.
        weight_decay (float): Weight decay coefficient for AdamW.
        ema_decay (float): Decay factor for the EMA.
        N_sup (int): Maximum number of supervision steps.
        n (int): Number of latent updates per recursion process.
        T (int): Number of recursion processes per supervision step.
        one_step_grad (bool): Whether to use one-step gradient computation.
        seed (int): Random seed for reproducible mini-batch sampling.

    Returns:
        dict: Contains:
            ema: Exponential moving average tracker.
            optimizer: AdamW optimizer.
            history: List of training results for every mini-batch.
    """

    # Create the AdamW optimizer with the specified hyperparameters.
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay
    )

    # Initialize EMA before the first optimizer update.
    ema = EMA(model, decay=ema_decay)

    # Create a seeded random generator for reproducible sampling.
    g = torch.Generator().manual_seed(seed)

    # Store the training results from every mini-batch.
    history = []

    # Run the outer training loop.
    for _ in range(n_batches):

        # Randomly sample indices for the current mini-batch.
        # Sampling is performed with replacement.
        idx = torch.randint(
            0,
            len(puzzles),
            (batch_size,),
            generator=g
        )

        # Select the corresponding puzzles and their solutions.
        batch_puzzles = puzzles[idx]
        batch_solutions = solutions[idx]

        # Perform deep supervision and update the model parameters.
        out = train_step(
            model,
            opt,
            batch_puzzles,
            batch_solutions,
            N_sup=N_sup,
            n=n,
            T=T,
            ema=ema,
            one_step_grad=one_step_grad
        )

        # Record the results from the current mini-batch.
        history.append(out)

    # Return the EMA tracker, optimizer, and complete training history.
    return {
        "ema": ema,
        "optimizer": opt,
        "history": history
    }

