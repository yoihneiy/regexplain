"""GATA1 motif and the two checks that must pass before training.

Handout Section 3: the motif needs >= 8 bits, and a PWM scan must reach
AUROC >= 0.9. If either fails, fix the matrix, not the model.

    python motif.py
"""
import numpy as np

BASES = "ACGT"

# Tier 0 background base frequencies: A, C, G, T.
BACKGROUND = np.array([0.3, 0.2, 0.2, 0.3])

# GATA1 PFM. 7 positions x 4 bases, ACGT order. Consensus TGATAAG.
GATA1_PFM = np.array([
    [0.10, 0.05, 0.05, 0.80],   # T
    [0.03, 0.03, 0.91, 0.03],   # G
    [0.91, 0.03, 0.03, 0.03],   # A
    [0.03, 0.03, 0.03, 0.91],   # T
    [0.91, 0.03, 0.03, 0.03],   # A
    [0.88, 0.04, 0.04, 0.04],   # A
    [0.05, 0.05, 0.85, 0.05],   # G
])

MOTIF_WIDTH = GATA1_PFM.shape[0]


def information_content(pfm=GATA1_PFM, background=BACKGROUND):
    """Total bits in the motif. More bits = easier to learn."""
    return float(np.sum(pfm * np.log2(pfm / background)))


def consensus(pfm=GATA1_PFM):
    """Most likely base at each position, as a string."""
    return "".join(BASES[i] for i in pfm.argmax(axis=1))


def log_odds_matrix(pfm=GATA1_PFM, background=BACKGROUND):
    """PFM -> PWM. Turns probabilities into scores you can add up."""
    return np.log2(pfm / background)


def scan_max_score(seqs, lom=None):
    """Best 7 bp window score in each sequence.

    seqs: (n, L) ints, A,C,G,T = 0,1,2,3
    returns: (n,) best scores

    Forward strand only. The simulation embeds motifs forward only.
    """
    if lom is None:
        lom = log_odds_matrix()
    n, length = seqs.shape
    best = np.full(n, -np.inf)

    # SUBOPTIMAL: loops over every window. This is a convolution and could be
    # one vectorised call. It runs twice in the whole project, so it stays.
    for start in range(length - MOTIF_WIDTH + 1):
        window = seqs[:, start:start + MOTIF_WIDTH].astype(int)
        score = np.zeros(n)
        for j in range(MOTIF_WIDTH):
            score += lom[j, window[:, j]]
        best = np.maximum(best, score)
    return best


if __name__ == "__main__":
    ic = information_content()
    print(f"consensus            {consensus()}")
    print(f"width                {MOTIF_WIDTH} bp")
    print(f"information content  {ic:.2f} bits")
    print(f"check (>= 8 bits)    {'PASS' if ic >= 8.0 else 'FAIL'}")
