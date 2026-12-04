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

## Results

```
[1] 4x4 Sudoku: 1000 training puzzles and 200 test puzzles, all different, each with one solution; 5.5 of 16 cells given on average (4 to 6)
    puzzle   .3.. / 2... / ..41 / .4.3
    solution 4312 / 2134 / 3241 / 1423
    The paper trains on 1,000 Sudoku-Extreme puzzles (9x9, 81 cells) and tests on 423,000. A prediction counts only when every cell is right.

[2] Effective depth T (n + 1) n_layers per supervision step   [1s]
    HRM (T=2, n=2, 4 layers)   evaluations  6, with gradients 2, depth per step 24, over 16 supervision steps 384
    TRM (T=3, n=6, 2 layers)   evaluations 21, with gradients 7, depth per step 42, over 16 supervision steps 672
    TRM T=2, n=2               evaluations  6, with gradients 3, depth per step 12, over 16 supervision steps 192
    TRM T=1, n=2               evaluations  3, with gradients 3, depth per step  6, over 16 supervision steps 96
    TRM 4 layers, n=3          evaluations 12, with gradients 4, depth per step 48, over 16 supervision steps 768

[3] TRM with the paper's recursion (T=3, n=6, one 2-layer attention-free network), width 32, 50 batches of 32, up to 6 supervision steps   [1s]
    15,713 parameters (the paper: 5M); 153 optimiser steps in 4s
    supervision steps per batch: first 10 batches 6.0, last 10 batches 1.0 (halting drops puzzles whose q > 0)
    cross-entropy + halting loss at the first supervision step: first batch 1.731, last batch 0.622
    test accuracy (%) after each supervision step, averaged weights: 84.0  93.0  94.0  95.0  95.0  95.0
    the same with the last weights instead of the average (no EMA):  88.5  95.0  95.0  94.5  95.0  95.0
    accuracy on 200 training puzzles (averaged weights, last step): 99.0
    Q head at the last step: says solved on 200 of 200 test puzzles, 190 are solved, and it is right about 190
    of the 32 test puzzles wrong after step 1, 22 are right after step 6: later supervision steps repair earlier answers

[4] Ablations: one change at a time, same seed, same 50 batches, averaged weights   [5s]
    row                             depth  params  opt steps  seconds   test acc % after step 1 / last   paper (Sudoku-Extreme)
    TRM (T=3, n=6)                     42  15,713        153        4             84.0 /  95.0          87.4
    T=2, n=2                           12  15,713        160        1             74.5 /  97.0          73.7
    T=1, n=2                            6  15,713        200        1             52.0 /  95.0          63.2
    separate networks for z and y      42  31,073        147        2             69.0 /  88.5          82.4
    4 layers, n=3                      48  31,073        180        3             55.0 /  70.5          79.5
    1-step gradient                    42  15,713        156        2             80.0 /  97.5          56.5
    no EMA (last weights of row 1)     42  15,713        153                      88.5 /  95.0          79.9
    1 supervision step                 42  15,713        153        2             90.0 /  90.0          not in the paper's table
    (the 1-supervision-step row gets 153 batches, so it takes as many optimiser steps as row 1; the analysis quoted in the paper measured HRM on ARC-AGI at 19% with one supervision step and 39% with deep supervision)

[5] Reading the numbers   [18s]
    Deep supervision: the default model goes from 84.0% after supervision step 1 to 95.0% after step 6, and the model trained with 1 supervision step ends at 90.0%.
    Recursion and the first answer: step-1 accuracy is 52.0% at depth 6, 74.5% at depth 12 and 84.0% at depth 42; it rises with the depth.
    The ablation order: in the paper every one of these 5 changes lowers the accuracy. Here 2 of 5 end below the default's 95.0%: separate networks for z and y; 4 layers, n=3.
    The EMA row: 95.0% with the last weights against 95.0% with the averaged ones.
    Self-attention (74.7% in the paper against 87.4% for the sequence MLP) is built and tested in the steps but not trained here: in our
    trials it solved no test puzzle within 1,200 optimiser steps on this grid, with a learned position vector in place of the paper's rotary embeddings.
    This small run should not be read as evidence for or against the paper's ordering. It uses one seed, and in our trials a second seed moved single rows by about ten points,
    which is as large as most gaps between rows. A 4x4 grid has only 288 solved grids and needs short chains of deductions, so shallow settings catch up after a few supervision steps;
    the paper's gaps (87.4% against 56.5% for the 1-step gradient, 73.7% for T=2, n=2) come from hard 9x9 puzzles trained for 60,000 epochs on a GPU.
    Settings changed from the paper: 4x4 puzzles generated here instead of Sudoku-Extreme; width 32 instead of 512; feed-forward expansion 2; batch 32 instead of 768;
    learning rate 0.003 instead of 1e-4; weight decay 0.1 instead of 1.0; EMA 0.95 instead of 0.999 (0.999 averages over 1,000 steps, more than this whole run); 6 supervision steps
    instead of 16; no warm-up, no data augmentation, plain softmax cross-entropy instead of the stable-max loss. The rows for HRM itself and for
    HRM's two-pass halting are not rerun.

total time 18s
```
