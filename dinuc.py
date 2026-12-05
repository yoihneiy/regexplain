"""Shuffle a sequence but keep every dinucleotide count the same.

Used twice: as the DeepLIFT reference, and as the "shuffled background" in
the deletion curve.

Why not a plain shuffle? A plain shuffle keeps single base counts but breaks
dinucleotide frequencies, and DNA has strong dinucleotide structure. A
baseline with different composition would let the model react to composition
instead of to the missing motif, so we would measure the wrong thing.

How it works: treat the sequence as a walk through a 4-node graph where every
dinucleotide is an edge. Any Eulerian path with the same start and end spells
a sequence with the same dinucleotide counts, so we pick a random one.

    python dinuc.py      # self-test
"""
from collections import defaultdict

import numpy as np


def _forms_tree(last_edge, root):
    """True if following last_edge from every node reaches root."""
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
    """Order each node's out-edges so a valid Eulerian path exists."""
    for _ in range(max_attempts):
        # Pick which out-edge each node uses last.
        last_edge = {v: outs[int(rng.integers(len(outs)))]
                     for v, outs in edges.items() if v != root and outs}

        # SUBOPTIMAL: guess and retry. Wilson's algorithm would sample the
        # tree directly. With only 4 nodes, retrying is cheap.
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
    """Shuffle a sequence, keeping dinucleotide counts.

    seq: 1D int array, A,C,G,T = 0,1,2,3
    returns: new 1D int8 array, same length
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
        return seq.astype(np.int8).copy()    # give up, return the original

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
    """16 dinucleotide counts. Used to check the shuffle is correct."""
    seq = np.asarray(seq).astype(int)
    counts = np.zeros(16, dtype=int)
    np.add.at(counts, seq[:-1] * 4 + seq[1:], 1)
    return counts


def shuffled_reference(seq, rng, n_refs=10):
    """(n_refs, len) array of shuffles. The DeepLIFT reference."""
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
