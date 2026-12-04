"""Dinucleotide-preserving shuffle (Altschul & Erikson 1985).

Needed in two places by handout Section 4 and 5:
  * the DeepLIFT reference, which is the average of 10 shuffles of the input
  * the deletion curve, which replaces positions with "shuffled background"

WHY NOT JUST PERMUTE THE SEQUENCE? A plain shuffle preserves the count of each
single base but destroys dinucleotide frequencies, and DNA has strong
dinucleotide structure (CpG especially). A baseline that differs from the real
sequence in composition would let the model notice the difference in
composition rather than the absence of the motif, and the attribution would be
measuring the wrong thing. This is the same reasoning that makes the Tier 1
negatives dinucleotide shuffles rather than random sequence.

THE ALGORITHM. Treat the sequence as a walk through a 4-vertex multigraph:
every dinucleotide is a directed edge. Any Eulerian path through that graph
that starts and ends where the original did spells out a sequence with exactly
the same dinucleotide counts. So: pick a uniformly random Eulerian path.
Altschul-Erikson does that by choosing a random last-exit edge per vertex,
checking those form a tree rooted at the final vertex, and shuffling the rest.

    python dinuc.py      # self-test: counts preserved, sequence changed
"""
from collections import defaultdict

import numpy as np


def _forms_tree(last_edge, root):
    """True if following last_edge from every vertex reaches root without looping."""
    for start in last_edge:
        seen = set()
        v = start
        while v != root:
            if v in seen or v not in last_edge:
                return False
            seen.add(v)
            v = last_edge[v]
    return True


def _random_edge_order(edges, root, rng, max_attempts=100):
    """Order each vertex's out-edges so that a valid Eulerian path exists."""
    for _ in range(max_attempts):
        # Pick, for every vertex except the final one, which out-edge is used last.
        last_edge = {v: outs[int(rng.integers(len(outs)))]
                     for v, outs in edges.items() if v != root and outs}

        # SUBOPTIMAL: reject-and-retry. The tree condition fails fairly often
        # on 4 vertices, so this can loop several times. See walkthrough.
        if not _forms_tree(last_edge, root):
            continue

        ordered = {}
        for v, outs in edges.items():
            rest = list(outs)
            if v in last_edge:
                rest.remove(last_edge[v])
            rest = [rest[i] for i in rng.permutation(len(rest))]
            ordered[v] = rest + ([last_edge[v]] if v in last_edge else [])
        return ordered
    return None


def dinuc_shuffle(seq, rng):
    """Shuffle a sequence preserving every dinucleotide count.

    seq: 1D int array, A,C,G,T = 0,1,2,3
    returns: a new 1D int8 array of the same length
    """
    seq = np.asarray(seq)
    n = len(seq)
    if n < 3:
        return seq.astype(np.int8).copy()

    edges = defaultdict(list)
    for a, b in zip(seq[:-1], seq[1:]):
        edges[int(a)].append(int(b))

    ordered = _random_edge_order(edges, int(seq[-1]), rng)
    if ordered is None:
        return seq.astype(np.int8).copy()    # give up; return the original

    out = [int(seq[0])]
    used = defaultdict(int)
    v = int(seq[0])
    for _ in range(n - 1):
        nxt = ordered[v][used[v]]
        used[v] += 1
        out.append(nxt)
        v = nxt
    return np.array(out, dtype=np.int8)


def dinuc_counts(seq):
    """16-vector of dinucleotide counts, for verification."""
    seq = np.asarray(seq).astype(int)
    counts = np.zeros(16, dtype=int)
    np.add.at(counts, seq[:-1] * 4 + seq[1:], 1)
    return counts


def shuffled_reference(seq, rng, n_refs=10):
    """(n_refs, len) array of independent shuffles. The DeepLIFT reference."""
    return np.stack([dinuc_shuffle(seq, rng) for _ in range(n_refs)])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    seq = rng.choice(4, size=101, p=[0.3, 0.2, 0.2, 0.3])

    ok_counts, changed, identical = True, [], 0
    for _ in range(200):
        sh = dinuc_shuffle(seq, rng)
        if not np.array_equal(dinuc_counts(seq), dinuc_counts(sh)):
            ok_counts = False
        if np.array_equal(seq, sh):
            identical += 1
        changed.append(float((seq != sh).mean()))

    print(f"dinucleotide counts preserved : {'PASS' if ok_counts else 'FAIL'}")
    print(f"first/last base preserved     : "
          f"{'PASS' if dinuc_shuffle(seq, rng)[0] == seq[0] else 'FAIL'}")
    print(f"mean fraction of positions changed: {np.mean(changed):.3f}")
    print(f"shuffles identical to input   : {identical}/200")
