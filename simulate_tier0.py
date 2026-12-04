"""Generate the Tier 0 simulated dataset (handout Section 3).

101 bp background sequences; half of them get 1-3 non-overlapping GATA1
instances embedded at random positions. The embedded-position mask is saved
alongside, and that mask is the ground truth for E2's motif AUPRC.

The handout requires this to be a script, not a committed data file:

    python simulate_tier0.py --seed 0 --out data/tier0_seed0.npz
    python simulate_tier0.py --seed 1 --out data/tier0_seed1.npz

Seed 1 is an independently simulated dataset used to train the second model,
which is what makes E3's transferability metric possible (Section 2).
"""
import argparse
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from motif import (BACKGROUND, GATA1_PFM, MOTIF_WIDTH, consensus,
                   information_content, scan_max_score)


def sample_motif_instance(rng):
    """Draw one realisation of the motif from the PFM.

    Each position is sampled independently from its own column, so instances
    are fuzzy: the consensus TGATAAG is the most likely draw, not the only one.
    """
    # SUBOPTIMAL: one rng.choice call per column, 7 calls per instance.
    return np.array([rng.choice(4, p=GATA1_PFM[j]) for j in range(MOTIF_WIDTH)],
                    dtype=np.int8)


def choose_positions(rng, length, n_instances, width, max_attempts=100):
    """Pick n_instances non-overlapping start positions by rejection sampling."""
    starts = []
    for _ in range(max_attempts):
        if len(starts) == n_instances:
            break
        s = int(rng.integers(0, length - width + 1))
        # SUBOPTIMAL: linear scan over accepted starts. Fine for <= 3 of them.
        if all(abs(s - t) >= width for t in starts):
            starts.append(s)
    return sorted(starts)


def simulate(n=10000, length=101, seed=0, max_instances=3):
    """Return (seqs, y, mask) for n simulated sequences.

    seqs: (n, length) int8, A,C,G,T = 0,1,2,3
    y:    (n,) float32, 1.0 if any motif instance was embedded
    mask: (n, length) bool, True at every embedded motif nucleotide
    """
    rng = np.random.default_rng(seed)

    # Background: every position drawn independently from BACKGROUND.
    seqs = rng.choice(4, size=(n, length), p=BACKGROUND).astype(np.int8)
    y = np.zeros(n, dtype=np.float32)
    mask = np.zeros((n, length), dtype=bool)
    y[:n // 2] = 1.0

    # SUBOPTIMAL: a Python loop over all n sequences. ~10k iterations, each
    # doing a handful of small numpy calls. Takes a couple of seconds.
    for i in range(n):
        if y[i] == 0.0:
            continue
        k = int(rng.integers(1, max_instances + 1))
        for start in choose_positions(rng, length, k, MOTIF_WIDTH):
            seqs[i, start:start + MOTIF_WIDTH] = sample_motif_instance(rng)
            mask[i, start:start + MOTIF_WIDTH] = True

    # Shuffle so positives are not all at the front.
    perm = rng.permutation(n)
    return seqs[perm], y[perm], mask[perm]


def make_splits(n, rng, fractions=(0.7, 0.15, 0.15)):
    """Random train/val/test assignment.

    A random split is legitimate here and ONLY here: Tier 0 sequences are
    independent draws, so there is nothing to leak between them. Tier 1 is the
    opposite case and its chromosome-held-out splits must never be re-split.
    """
    idx = rng.permutation(n)
    n_train = int(fractions[0] * n)
    n_val = int(fractions[1] * n)
    split = np.empty(n, dtype=object)
    split[idx[:n_train]] = "train"
    split[idx[n_train:n_train + n_val]] = "val"
    split[idx[n_train + n_val:]] = "test"
    return split.astype(str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--length", type=int, default=101)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/tier0_seed0.npz")
    args = ap.parse_args()

    # GATE 1: information content. Refuse to generate a degenerate motif.
    ic = information_content()
    print(f"motif consensus       {consensus()}  ({MOTIF_WIDTH} bp)")
    print(f"information content   {ic:.2f} bits", end="  ")
    if ic < 8.0:
        raise SystemExit("FAIL: below 8 bits, fix the matrix (handout Section 3)")
    print("PASS")

    seqs, y, mask = simulate(args.n, args.length, args.seed)
    split = make_splits(len(y), np.random.default_rng(args.seed + 1000))

    # GATE 2: the Bayes-optimal ceiling. Score every window with the log-odds
    # matrix, take the per-sequence max, and check it separates the labels.
    # This is the best any classifier could do, so if it is low the task is
    # broken and no amount of training will rescue it.
    ceiling = roc_auc_score(y, scan_max_score(seqs))
    print(f"PWM-scan ceiling      AUROC {ceiling:.3f}", end="  ")
    if ceiling < 0.9:
        raise SystemExit("FAIL: below 0.9, fix the matrix (handout Section 3)")
    print("PASS")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, seqs=seqs, y=y, mask=mask, split=split)

    print(f"\nwrote {args.out}")
    for name in ("train", "val", "test"):
        m = split == name
        print(f"  {name:6s} n={m.sum():6d}  positives={int(y[m].sum()):6d}")
    print(f"  motif nucleotides: {mask.sum():,} of {mask.size:,} "
          f"({100 * mask.mean():.2f}%)")


if __name__ == "__main__":
    main()
