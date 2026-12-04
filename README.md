# Tiny Recursive Model (TRM) from Scratch in PyTorch

Less is More: Recursive Reasoning with Tiny Networks (Jolicoeur-Martineau, 2025), rebuilt in PyTorch at CPU scale on 4x4 Sudoku puzzles generated inside the project. Build the tiny network the paper recurses on: RMS normalisation, bias-free SwiGLU layers, a two-layer block that mixes the cells of the grid with an MLP over the sequence instead of self-attention, and the self-attention version as a switch. Wrap it in the Tiny Recursive Model: an embedded question x, a current answer y and a latent z; n updates of z followed by one update of y; T - 1 of those recursions without gradients and one with the full backward pass; deep supervision that carries y and z, detached, from one supervision step to the next; a halting head trained with one binary cross-entropy and no extra forward pass; and an exponential moving average of the weights. Then train it on 1,000 puzzles and rerun the paper's ablations at small scale: fewer recursions, two networks instead of one, four layers instead of two, the one-step gradient, no moving average and a single supervision step. Every result is printed next to the paper's Sudoku-Extreme number, with the places where the small run does not reproduce the paper stated plainly.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** rms_norm
- [x] **2.** SwiGLU
- [x] **3.** Attention
- [x] **4.** Block
- [x] **5.** TinyNet
- [x] **6.** TRM
- [x] **7.** latent_recursion
- [x] **8.** deep_recursion
- [x] **9.** effective_depth
- [x] **10.** trm_loss
- [x] **11.** EMA
- [x] **12.** train_step
- [x] **13.** predict
- [x] **14.** train_trm

---

Built on Deep-ML.
