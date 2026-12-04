"""The two required xAI methods: ISM and DeepLIFT (handout Section 4).

Both return the same two things for each sequence, so they can be compared
directly:
  * a full (4, L) matrix, one score per base per position, used for the logo
  * a (L,) per-position importance vector, used for every metric

CONVENTION: higher = more important. For ISM that means "disrupting this
position costs the model the most probability".
"""
import numpy as np
import torch
from captum.attr import DeepLift

from dinuc import dinuc_shuffle
from tier1_loader import onehot


def predict(net, X, batch_size=1024):
    """Predicted probabilities for a (n, 4, L) float32 array or tensor."""
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(X)
    net.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            chunks.append(torch.sigmoid(net(X[i:i + batch_size])).squeeze(1))
    return torch.cat(chunks).numpy()


# --------------------------------------------------------------------------
# In-silico mutagenesis
# --------------------------------------------------------------------------

def ism(net, seqs, batch_size=1024):
    """Exhaustive single-substitution scan.

    Returns (deltas, importance):
      deltas     (n, 4, L) change in predicted probability, p(mutant) - p(original)
      importance (n, L)    mean probability LOST over the 3 alternative bases
    """
    n, L = seqs.shape
    deltas = np.zeros((n, 4, L), dtype=np.float32)
    p_orig = predict(net, onehot(seqs))

    # SUBOPTIMAL: one sequence at a time. All n*4*L mutants could be batched
    # together, but at n=200 that is 80,800 sequences held in memory at once.
    # Per-sequence keeps peak memory at 404 rows. See walkthrough.
    for i in range(n):
        # Build every single-base variant: variants[b, p] is the sequence with
        # position p forced to base b.
        variants = np.tile(seqs[i], (4, L, 1))
        variants[:, np.arange(L), np.arange(L)] = np.arange(4)[:, None]

        # SUBOPTIMAL: this includes the 101 "variants" that re-write a position
        # with the base already there, so 25% of the forward passes are
        # recomputing p_orig. The handout's 3L budget skips them.
        probs = predict(net, onehot(variants.reshape(4 * L, L)), batch_size)
        deltas[i] = probs.reshape(4, L) - p_orig[i]

    # Importance: average probability lost across the three real substitutions.
    # The wild-type entry is zero by construction, so summing over all four and
    # dividing by three gives exactly the mean over the alternatives.
    importance = -deltas.sum(axis=1) / 3.0
    return deltas, importance


# --------------------------------------------------------------------------
# DeepLIFT
# --------------------------------------------------------------------------

def deeplift(net, seqs, reference="shuffle", rng=None, n_refs=10):
    """DeepLIFT attributions via Captum's Rescale rule.

    reference:
      "shuffle" average the attributions over n_refs dinucleotide shuffles
                of the sequence itself (the field standard)
      "uniform" a single flat 0.25 baseline (the comparison the handout asks
                for in Section 4's reference-sensitivity check)

    Returns (attrs, importance):
      attrs      (n, 4, L) per-base attribution
      importance (n, L)    per-position, summed over the 4 channels
    """
    net.eval()
    dl = DeepLift(net)
    n, L = seqs.shape
    attrs = np.zeros((n, 4, L), dtype=np.float32)

    X = torch.from_numpy(onehot(seqs))

    for i in range(n):
        if reference == "uniform":
            baselines = torch.full((1, 4, L), 0.25)
            inputs = X[i:i + 1]
        elif reference == "shuffle":
            refs = np.stack([dinuc_shuffle(seqs[i], rng) for _ in range(n_refs)])
            baselines = torch.from_numpy(onehot(refs))
            # Repeat the input so each row pairs with its own baseline; Captum
            # then returns n_refs attributions that we average.
            inputs = X[i:i + 1].repeat(n_refs, 1, 1)
        else:
            raise ValueError(f"unknown reference {reference!r}")

        # target=0 because the model has a single output column.
        a = dl.attribute(inputs, baselines=baselines, target=0)
        attrs[i] = a.detach().numpy().mean(axis=0)

    # Summing over the base axis collapses "which base contributed" into
    # "how much did this position matter", which is what every metric needs.
    return attrs, attrs.sum(axis=1)
