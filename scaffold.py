"""
Tiny Recursive Model (TRM) from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Tiny Recursive Model (TRM) from Scratch in PyTorch (Jolicoeur-Martineau, 2025).

Story: generate 4x4 Sudoku puzzles with one solution each; count the effective depth of HRM and of
TRM; train the paper's TRM (one 2-layer attention-free network, T = 3 recursions of n = 6 latent
updates and one answer update, deep supervision with halting, an EMA of the weights) on 1,000
puzzles and watch the answer improve from one supervision step to the next; then rerun the paper's
ablations one change at a time: fewer recursions, two networks, four layers, the 1-step gradient,
no EMA, a single supervision step (self-attention is built as a switch but not trained here). The paper trains 5M to 7M parameter models on
9x9 Sudoku-Extreme for 60,000 epochs on a GPU; ours have about 16,000 parameters and train for a
few hundred optimiser steps on one CPU, so every number is printed next to the paper's as a
comparison of method, not a reproduction of its accuracies.
"""
import copy
import math
import time
import torch


def make_sudoku(n_puzzles, seed=0, min_given=4, max_given=6):
    """4x4 Sudoku puzzles with exactly one solution: returns (puzzles, solutions), two (n_puzzles, 16) int64 tensors.

    A solved grid holds the digits 1 to 4 once in every row, every column and every 2x2 box; there are 288 of them.
    A puzzle is a solved grid with all but min_given..max_given cells blanked (token 0), kept only when exactly
    one of the 288 grids agrees with the cells that are left. Cells are read row by row. Puzzles are distinct
    within one call, and the same seed always gives the same puzzles (the random module of Python)."""
    import itertools, random
    rows = list(itertools.permutations((1, 2, 3, 4)))
    grids = []
    for a in rows:
        for b in rows:
            if len({a[0], a[1], b[0], b[1]}) < 4 or len({a[2], a[3], b[2], b[3]}) < 4:
                continue
            for c in rows:
                if any(c[j] in (a[j], b[j]) for j in range(4)):
                    continue
                for d in rows:
                    if any(d[j] in (a[j], b[j], c[j]) for j in range(4)):
                        continue
                    if len({c[0], c[1], d[0], d[1]}) < 4 or len({c[2], c[3], d[2], d[3]}) < 4:
                        continue
                    grids.append(a + b + c + d)
    rng = random.Random(seed)
    seen, puzzles, solutions = set(), [], []
    while len(puzzles) < n_puzzles:
        g = grids[rng.randrange(len(grids))]
        cells = sorted(rng.sample(range(16), rng.randint(min_given, max_given)))
        if sum(all(h[c] == g[c] for c in cells) for h in grids) != 1:
            continue
        p = tuple(g[c] if c in cells else 0 for c in range(16))
        if p in seen:
            continue
        seen.add(p)
        puzzles.append(p)
        solutions.append(g)
    return torch.tensor(puzzles), torch.tensor(solutions)


# Sudoku-Extreme test accuracy (%) printed in the paper, by ablation row.
PAPER = {"TRM (T=3, n=6)": 87.4, "T=2, n=2": 73.7, "T=1, n=2": 63.2, "separate networks for z and y": 82.4,
         "4 layers, n=3": 79.5, "self-attention": 74.7, "1-step gradient": 56.5, "no EMA": 79.9}
N_TRAIN, N_TEST = 1000, 200
D, EXPANSION, BATCH, N_BATCHES, N_SUP = 32, 2, 32, 50, 6
LR, WEIGHT_DECAY, EMA_DECAY = 3e-3, 0.1, 0.95


def show(grid):
    return " / ".join("".join("." if v == 0 else str(v) for v in grid[r:r + 4]) for r in range(0, 16, 4))


def exact(answers, solutions):
    """Exact-match accuracy (%) after every supervision step."""
    return [100.0 * (a == solutions).all(dim=1).float().mean().item() for a in answers]


def run(data, n=6, T=3, n_layers=2, attention=False, separate=False, one_step_grad=False, N_sup=N_SUP, n_batches=N_BATCHES):
    """Train one model from the same seed and test its averaged weights. Returns a dict of results."""
    Xtr, Ytr, Xte, Yte = data
    torch.manual_seed(0)
    model = TRM(5, D, 16, n_layers=n_layers, attention=attention, separate=separate, expansion=EXPANSION)
    t0 = time.time()
    out = train_trm(model, Xtr, Ytr, n_batches, BATCH, LR, WEIGHT_DECAY, EMA_DECAY, N_sup, n, T, one_step_grad, seed=0)
    seconds = time.time() - t0
    averaged = out["ema"].averaged(model)
    answers, q = predict(averaged, Xte, N_sup, n, T)
    return {"model": model, "averaged": averaged, "history": out["history"], "seconds": seconds,
            "params": sum(p.numel() for p in model.parameters()), "acc": exact(answers, Yte), "answers": answers, "q": q,
            "opt_steps": sum(len(h["losses"]) for h in out["history"]),
            "depth": effective_depth(T, n, n_layers, N_sup, one_step_grad), "N_sup": N_sup, "n": n, "T": T}


def main():
    t0 = time.time()
    torch.set_num_threads(1)

    # ---- 1. The puzzles ----
    puzzles, solutions = make_sudoku(N_TRAIN + N_TEST, seed=0)
    data = (puzzles[:N_TRAIN], solutions[:N_TRAIN], puzzles[N_TRAIN:], solutions[N_TRAIN:])
    Xtr, Ytr, Xte, Yte = data
    given = (puzzles > 0).sum(dim=1).float()
    print(f"[1] 4x4 Sudoku: {N_TRAIN} training puzzles and {N_TEST} test puzzles, all different, each with one solution;"
          f" {given.mean():.1f} of 16 cells given on average ({int(given.min())} to {int(given.max())})")
    print(f"    puzzle   {show(puzzles[0].tolist())}\n    solution {show(solutions[0].tolist())}")
    print("    The paper trains on 1,000 Sudoku-Extreme puzzles (9x9, 81 cells) and tests on 423,000. A prediction counts"
          " only when every cell is right.")

    # ---- 2. Effective depth of the settings compared below ----
    print(f"\n[2] Effective depth T (n + 1) n_layers per supervision step   [{time.time() - t0:.0f}s]")
    for name, T, n, layers, one in [("HRM (T=2, n=2, 4 layers)", 2, 2, 4, True), ("TRM (T=3, n=6, 2 layers)", 3, 6, 2, False),
                                    ("TRM T=2, n=2", 2, 2, 2, False), ("TRM T=1, n=2", 1, 2, 2, False), ("TRM 4 layers, n=3", 3, 3, 4, False)]:
        e = effective_depth(T, n, layers, 16, one)
        print(f"    {name:26s} evaluations {e['evaluations']:2d}, with gradients {e['with_gradient']}, depth per step"
              f" {e['per_step']:2d}, over 16 supervision steps {e['total']}")

    # ---- 3. The default TRM ----
    print(f"\n[3] TRM with the paper's recursion (T=3, n=6, one 2-layer attention-free network), width {D}, {N_BATCHES} batches"
          f" of {BATCH}, up to {N_SUP} supervision steps   [{time.time() - t0:.0f}s]")
    base = run(data)
    h = base["history"]
    k = len(h) // 5
    print(f"    {base['params']:,} parameters (the paper: 5M); {base['opt_steps']} optimiser steps in {base['seconds']:.0f}s")
    print(f"    supervision steps per batch: first {k} batches {sum(len(x['losses']) for x in h[:k]) / k:.1f},"
          f" last {k} batches {sum(len(x['losses']) for x in h[-k:]) / k:.1f} (halting drops puzzles whose q > 0)")
    print(f"    cross-entropy + halting loss at the first supervision step: first batch {h[0]['losses'][0]:.3f}, last batch {h[-1]['losses'][0]:.3f}")
    print("    test accuracy (%) after each supervision step, averaged weights: " + "  ".join(f"{a:.1f}" for a in base["acc"]))
    raw = exact(predict(base["model"], Xte, N_SUP, 6, 3)[0], Yte)
    train_acc = exact(predict(base["averaged"], Xtr[:N_TEST], N_SUP, 6, 3)[0], Ytr[:N_TEST])[-1]
    print("    the same with the last weights instead of the average (no EMA):  " + "  ".join(f"{a:.1f}" for a in raw))
    print(f"    accuracy on {N_TEST} training puzzles (averaged weights, last step): {train_acc:.1f}")
    solved = (base["answers"][-1] == Yte).all(dim=1)
    says = base["q"][-1] > 0
    print(f"    Q head at the last step: says solved on {int(says.sum())} of {N_TEST} test puzzles, {int(solved.sum())} are solved,"
          f" and it is right about {int((says == solved).sum())}")
    wrong_first = ~(base["answers"][0] == Yte).all(dim=1)
    print(f"    of the {int(wrong_first.sum())} test puzzles wrong after step 1, {int((wrong_first & solved).sum())} are right after step {N_SUP}:"
          " later supervision steps repair earlier answers")

    # ---- 4. The ablations ----
    print(f"\n[4] Ablations: one change at a time, same seed, same {N_BATCHES} batches, averaged weights   [{time.time() - t0:.0f}s]")
    rows = [("TRM (T=3, n=6)", base)]
    for name, kw in [("T=2, n=2", dict(n=2, T=2)), ("T=1, n=2", dict(n=2, T=1)),
                     ("separate networks for z and y", dict(separate=True)), ("4 layers, n=3", dict(n_layers=4, n=3)),
                     ("1-step gradient", dict(one_step_grad=True))]:
        rows.append((name, run(data, **kw)))
    single = run(data, N_sup=1, n_batches=base["opt_steps"])
    print("    row                             depth  params  opt steps  seconds   test acc % after step 1 / last   paper (Sudoku-Extreme)")
    for name, r in rows:
        print(f"    {name:30s} {r['depth']['per_step']:6d} {r['params']:7,d} {r['opt_steps']:10d} {r['seconds']:8.0f}"
              f"   {r['acc'][0]:14.1f} / {r['acc'][-1]:5.1f}          {PAPER[name]}")
    print(f"    {'no EMA (last weights of row 1)':30s} {base['depth']['per_step']:6d} {base['params']:7,d} {base['opt_steps']:10d} {'':>8s}"
          f"   {raw[0]:14.1f} / {raw[-1]:5.1f}          {PAPER['no EMA']}")
    print(f"    {'1 supervision step':30s} {single['depth']['per_step']:6d} {single['params']:7,d} {single['opt_steps']:10d} {single['seconds']:8.0f}"
          f"   {single['acc'][0]:14.1f} / {single['acc'][-1]:5.1f}          not in the paper's table")
    print(f"    (the 1-supervision-step row gets {base['opt_steps']} batches, so it takes as many optimiser steps as row 1; the analysis"
          " quoted in the paper measured HRM on ARC-AGI at 19% with one supervision step and 39% with deep supervision)")

    # ---- 5. What matches the paper and what does not ----
    print(f"\n[5] Reading the numbers   [{time.time() - t0:.0f}s]")
    first = [rows[2][1]["acc"][0], rows[1][1]["acc"][0], base["acc"][0]]
    print(f"    Deep supervision: the default model goes from {base['acc'][0]:.1f}% after supervision step 1 to {base['acc'][-1]:.1f}% after step {N_SUP},"
          f" and the model trained with 1 supervision step ends at {single['acc'][-1]:.1f}%.")
    print(f"    Recursion and the first answer: step-1 accuracy is {first[0]:.1f}% at depth 6, {first[1]:.1f}% at depth 12 and {first[2]:.1f}% at depth 42;"
          + (" it rises with the depth." if first[0] < first[1] < first[2] else " it does not rise steadily with the depth in this run."))
    changed = [(name, r) for name, r in rows[1:]]
    worse = [name for name, r in changed if r["acc"][-1] < base["acc"][-1]]
    print(f"    The ablation order: in the paper every one of these {len(changed)} changes lowers the accuracy. Here {len(worse)} of {len(changed)} end below"
          f" the default's {base['acc'][-1]:.1f}%" + (": " + "; ".join(worse) + "." if worse else "."))
    print(f"    The EMA row: {raw[-1]:.1f}% with the last weights against {base['acc'][-1]:.1f}% with the averaged ones.")
    print("    Self-attention (74.7% in the paper against 87.4% for the sequence MLP) is built and tested in the steps but not trained here: in our")
    print("    trials it solved no test puzzle within 1,200 optimiser steps on this grid, with a learned position vector in place of the paper's rotary embeddings.")
    print("    This small run should not be read as evidence for or against the paper's ordering. It uses one seed, and in"
          " our trials a second seed moved single rows by about ten points,")
    print("    which is as large as most gaps between rows. A 4x4 grid has only 288 solved grids and needs short chains of deductions, so"
          " shallow settings catch up after a few supervision steps;")
    print("    the paper's gaps (87.4% against 56.5% for the 1-step gradient, 73.7% for T=2, n=2) come from hard 9x9 puzzles trained for 60,000 epochs on a GPU.")
    print(f"    Settings changed from the paper: 4x4 puzzles generated here instead of Sudoku-Extreme; width {D} instead of 512;"
          f" feed-forward expansion {EXPANSION}; batch {BATCH} instead of 768;")
    print(f"    learning rate {LR:g} instead of 1e-4; weight decay {WEIGHT_DECAY:g} instead of 1.0; EMA {EMA_DECAY:g} instead of 0.999"
          f" (0.999 averages over 1,000 steps, more than this whole run); {N_SUP} supervision steps")
    print("    instead of 16; no warm-up, no data augmentation, plain softmax cross-entropy instead of the stable-max loss."
          " The rows for HRM itself and for")
    print("    HRM's two-pass halting are not rerun.")
    print(f"\ntotal time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

