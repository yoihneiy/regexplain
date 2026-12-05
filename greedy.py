"""Greedy directed evolution: the cheap counterfactual baseline (Section 4).

Keep making the one substitution that raises P(bound) the most, stop when the
label flips. About 0.03 s per query. It is also the method most likely to find
an adversarial shortcut rather than real biology, which is why it is in the
comparison.

Plain greedy is deterministic and gives one answer, but we need k = 4. We get
k by forcing the FIRST edit to be the 1st, 2nd, 3rd or 4th best substitution,
then carrying on greedily. Say this in the report: it is why greedy's
diversity number is low by design.
"""
import numpy as np

from attribution import predict
from tier1_loader import onehot


def _score_all_substitutions(net, seq, editable):
    """P(bound) for every single substitution. Returns (4, n_editable)."""
    variants = np.tile(seq, (4, len(editable), 1))
    variants[:, np.arange(len(editable)), editable] = np.arange(4)[:, None]
    probs = predict(net, onehot(variants.reshape(-1, len(seq))))
    return probs.reshape(4, len(editable))


def greedy_counterfactual(net, seq, editable, threshold=0.5, max_edits=40,
                          first_choice=0):
    """One greedy counterfactual.

    first_choice: 0 takes the best opening move, 1 the second best, and so on.
    Returns (counterfactual, n_edits, final probability).
    """
    cur = seq.copy()
    n_edits = 0

    for step in range(max_edits):
        p_now = float(predict(net, onehot(cur[None, :]))[0])
        if p_now >= threshold:
            break

        probs = _score_all_substitutions(net, cur, editable)

        # Do not "substitute" a base for itself.
        probs[cur[editable], np.arange(len(editable))] = -np.inf

        # SUBOPTIMAL: sorts all 164 entries when only the top few are needed.
        # np.argpartition would be linear instead of n log n.
        order = np.argsort(probs, axis=None)[::-1]
        rank = first_choice if step == 0 else 0
        if rank >= len(order):
            break
        base, slot = np.unravel_index(order[rank], probs.shape)

        if probs[base, slot] <= p_now and step > 0:
            break                      # no improving move left

        cur[editable[slot]] = base
        n_edits += 1

    return cur, n_edits, float(predict(net, onehot(cur[None, :]))[0])


def greedy_batch(net, seqs, editable, k=4, threshold=0.5, max_edits=40):
    """k counterfactuals for each sequence.

    Returns (cfs, edits, probs) shaped (n, k, L), (n, k), (n, k).
    """
    n, L = seqs.shape
    cfs = np.zeros((n, k, L), dtype=np.int8)
    edits = np.zeros((n, k), dtype=int)
    probs = np.zeros((n, k), dtype=float)
    for i in range(n):
        for j in range(k):
            cf, e, p = greedy_counterfactual(net, seqs[i], editable, threshold,
                                             max_edits, first_choice=j)
            cfs[i, j], edits[i, j], probs[i, j] = cf, e, p
    return cfs, edits, probs
