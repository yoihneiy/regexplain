"""The GATA1 motif, and the two checks that gate the Tier 0 simulation.

Handout Section 3 is blunt about this: the motif must carry at least 8 bits of
information content, and a perfect PWM scan (the Bayes-optimal classifier for
this simulation) must reach AUROC >= 0.9 against the labels. If either check
fails, the fix is the matrix, not the model architecture.

    python motif.py          # prints consensus and information content
"""
import numpy as np

BASES = "ACGT"

# Tier 0 background base composition (handout Section 3): A, C, G, T.
BACKGROUND = np.array([0.3, 0.2, 0.2, 0.3])

# GATA1 position frequency matrix: 7 positions x 4 bases, ACGT column order.
# Consensus TGATAAG. Taken verbatim from handout Section 3.
GATA1_PFM = np.array([
    [0.10, 0.05, 0.05, 0.80],   # T (weak: W = A or T)
    [0.03, 0.03, 0.91, 0.03],   # G
    [0.91, 0.03, 0.03, 0.03],   # A
    [0.03, 0.03, 0.03, 0.91],   # T
    [0.91, 0.03, 0.03, 0.03],   # A
    [0.88, 0.04, 0.04, 0.04],   # A
    [0.05, 0.05, 0.85, 0.05],   # G
])

MOTIF_WIDTH = GATA1_PFM.shape[0]


def information_content(pfm=GATA1_PFM, background=BACKGROUND):
    """Total information content in bits: sum over the matrix of P*log2(P/bg).

    This is the relative entropy of the motif against the background. High
    values mean the motif is picky about which bases appear where, which is
    what makes the classification task learnable.
    """
    return float(np.sum(pfm * np.log2(pfm / background)))


def consensus(pfm=GATA1_PFM):
    """The single most likely base at each position, as a string."""
    return "".join(BASES[i] for i in pfm.argmax(axis=1))


def log_odds_matrix(pfm=GATA1_PFM, background=BACKGROUND):
    """PFM -> PWM. Converts probabilities into additive log2 scores.

    A window's total score is then just the sum of the per-position entries,
    which is a log-likelihood ratio: how much more likely this window is under
    the motif model than under the background model.
    """
    return np.log2(pfm / background)


def scan_max_score(seqs, lom=None):
    """Highest-scoring MOTIF_WIDTH window in each sequence (forward strand).

    seqs: (n, L) int array with A,C,G,T = 0,1,2,3
    returns: (n,) float array of best log-odds scores

    Forward strand only, which is correct here because the simulation embeds
    motifs on the forward strand only. Real genomic scanning (FIMO on Tier 1)
    must check both strands.
    """
    if lom is None:
        lom = log_odds_matrix()
    n, length = seqs.shape
    best = np.full(n, -np.inf)

    # SUBOPTIMAL: an explicit sweep over every window position, and within it a
    # loop over the 7 motif columns. Correct and easy to read, but it is really
    # a 1D convolution and could be done in one vectorised shot. See walkthrough.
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
