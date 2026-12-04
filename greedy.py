"""Greedy directed evolution: the cheap counterfactual baseline (Section 4).

Repeatedly make the single substitution that most increases P(bound), stop
when the label flips. About 0.03 s per query, so the handout says there is no
excuse for leaving it out. It is also the method most likely to be finding an
adversarial shortcut rather than biology, which is exactly why it belongs in
the comparison table.

DIVERSITY. Plain greedy is deterministic, so it yields one counterfactual, and
the handout asks for k = 4. We get k distinct ones by forcing the FIRST edit to
be the 1st, 2nd, 3rd or 4th best single substitution respectively, and running
greedily from there. State this in your report: it is a design choice, and it
is why greedy's diversity number is low by construction.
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

    first_choice: 0 takes the best opening substitution, 1 the second best,
                  and so on, which is how we manufacture diverse alternatives.

    Returns (counterfactual, n_edits, final_probability).
    """
    cur = seq.copy()
    n_edits = 0

    for step in range(max_edits):
        p_now = float(predict(net, onehot(cur[None, :]))[0])
        if p_now >= threshold:
            break

        probs = _score_all_substitutions(net, cur, editable)

        # Never "substitute" a base for itself.
        probs[cur[editable], np.arange(len(editable))] = -np.inf

        # SUBOPTIMAL: argsort over the whole (4, n_editable) grid when we only
        # need the top few entries. np.argpartition would do it in linear time.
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
    """k counterfactuals for each of the given sequences.

    Returns (cfs, edits, probs) with shapes (n, k, L), (n, k), (n, k).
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
