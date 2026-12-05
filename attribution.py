"""The two xAI methods: ISM and DeepLIFT (handout Section 4).

Both return the same two things per sequence, so they can be compared:
  * a (4, L) matrix, one score per base per position, used for the logo
  * an (L,) per-position score, used for every metric

Higher = more important.
"""
import numpy as np
import torch
from captum.attr import DeepLift

from dinuc import dinuc_shuffle
from tier1_loader import onehot


def predict(net, X, batch_size=1024):
    """Predicted probabilities for a (n, 4, L) array or tensor."""
    if isinstance(X, np.ndarray):
        X = torch.from_numpy(X)
    net.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            chunks.append(torch.sigmoid(net(X[i:i + batch_size])).squeeze(1))
    return torch.cat(chunks).numpy()


def ism(net, seqs, batch_size=1024):
    """Try every single-base change and see how much the prediction moves.

    Returns (deltas, importance):
      deltas     (n, 4, L) change in probability, p(mutant) - p(original)
      importance (n, L)    mean probability lost over the 3 other bases
    """
    n, L = seqs.shape
    deltas = np.zeros((n, 4, L), dtype=np.float32)
    p_orig = predict(net, onehot(seqs))

    # SUBOPTIMAL: one sequence at a time. Batching all n*4*L mutants would be
    # faster but would hold 80,800 sequences in memory at once.
    for i in range(n):
        # variants[b, p] = the sequence with position p changed to base b.
        variants = np.tile(seqs[i], (4, L, 1))
        variants[:, np.arange(L), np.arange(L)] = np.arange(4)[:, None]

        # SUBOPTIMAL: this includes 101 "changes" that put back the base
        # already there, so 25% of forward passes just recompute p_orig.
        probs = predict(net, onehot(variants.reshape(4 * L, L)), batch_size)
        deltas[i] = probs.reshape(4, L) - p_orig[i]

    # The wild-type entry is 0 by construction, so summing all four and
    # dividing by three gives the mean over the three real substitutions.
    importance = -deltas.sum(axis=1) / 3.0
    return deltas, importance


def deeplift(net, seqs, reference="shuffle", rng=None, n_refs=10):
    """DeepLIFT attributions from Captum.

    reference:
      "shuffle" average over n_refs dinucleotide shuffles of the sequence
      "uniform" one flat 0.25 baseline, for the sensitivity check

    Returns (attrs, importance):
      attrs      (n, 4, L) per-base attribution
      importance (n, L)    per-position, summed over the 4 bases
    """
    net.eval()
    dl = DeepLift(net)
    n, L = seqs.shape
    attrs = np.zeros((n, 4, L), dtype=np.float32)

    X = torch.from_numpy(onehot(seqs))

    # SUBOPTIMAL: one sequence at a time, same reason as above.
    for i in range(n):
        if reference == "uniform":
            baselines = torch.full((1, 4, L), 0.25)
            inputs = X[i:i + 1]
        elif reference == "shuffle":
            refs = np.stack([dinuc_shuffle(seqs[i], rng) for _ in range(n_refs)])
            baselines = torch.from_numpy(onehot(refs))
            # Repeat the input so each copy pairs with its own baseline.
            inputs = X[i:i + 1].repeat(n_refs, 1, 1)
        else:
            raise ValueError(f"unknown reference {reference!r}")

        # target=0 because the model has one output column.
        a = dl.attribute(inputs, baselines=baselines, target=0)
        attrs[i] = a.detach().numpy().mean(axis=0)

    # Summing over bases turns "which base mattered" into "did this position
    # matter", which is what the metrics need.
    return attrs, attrs.sum(axis=1)
