"""Scan sequences for the motif with FIMO (handout Section 1.3).

The CNN never sees the PWM and FIMO never sees the CNN, so "the counterfactual
made a FIMO hit that the original did not have" is an outside check, not the
model marking its own work.

Caveat for Tier 0, worth saying in the report: here the matrix that made the
data, the signal the CNN learned, and the matrix FIMO uses are all the same
matrix, so the check is not really independent. Only Tier 1 makes that
argument honestly, because there the answer key is JASPAR's CTCF matrix.

    python motif_scan.py      # self-test
"""
import numpy as np
from memelite import fimo

from motif import GATA1_PFM
from tier1_loader import onehot

# memelite's default, and the threshold the handout asks for.
DEFAULT_THRESHOLD = 1e-4


def scan(seqs, pfm=GATA1_PFM, threshold=DEFAULT_THRESHOLD, name="GATA1"):
    """Find motif hits.

    seqs: (n, L) ints, A,C,G,T = 0,1,2,3
    pfm:  (w, 4) matrix, ACGT column order

    Returns (has_hit, best_pvalue, hits):
      has_hit      (n,) bool
      best_pvalue  (n,) smallest p-value per sequence, 1.0 if no hit
      hits         raw DataFrame, used for annotating alignments
    """
    # memelite wants (4, w) and takes probabilities, not log-odds.
    motifs = {name: np.ascontiguousarray(pfm.T, dtype=np.float64)}

    # dim=0 gives one DataFrame per motif with a sequence_name column.
    # dim=1 drops sequences with no hits, which loses the mapping.
    #
    # SUBOPTIMAL: builds a full (n, 4, L) float32 array, 32x the size of the
    # int8 input, then throws it away. memelite only takes one-hot input.
    hits = fimo(motifs, onehot(seqs), threshold=threshold)[0]

    n = len(seqs)
    has_hit = np.zeros(n, dtype=bool)
    best_p = np.ones(n, dtype=float)
    for seq_idx, group in hits.groupby("sequence_name"):
        i = int(seq_idx)
        has_hit[i] = True
        best_p[i] = float(group["p-value"].min())
    return has_hit, best_p, hits


def motif_creation(originals, counterfactuals, **kw):
    """How often a counterfactual made a hit that was not there before.

    Only counts sequences whose original had no hit, since creating a motif
    where one already existed proves nothing.
    """
    # SUBOPTIMAL: two separate fimo calls, each paying numba's warm-up. One
    # combined scan would be faster, but keeping the two arrays apart makes
    # it obvious which is which. Mixing them up would flip the headline number.
    orig_hit, orig_p, _ = scan(originals, **kw)
    cf_hit, cf_p, _ = scan(counterfactuals, **kw)

    eligible = ~orig_hit
    created = cf_hit & eligible
    return {
        "n_eligible": int(eligible.sum()),
        "n_created": int(created.sum()),
        "creation_rate": float(created.sum() / eligible.sum()) if eligible.any() else float("nan"),
        "median_best_p_original": float(np.median(orig_p[eligible])) if eligible.any() else float("nan"),
        "median_best_p_counterfactual": float(np.median(cf_p[eligible])) if eligible.any() else float("nan"),
        "created_mask": created,
    }


if __name__ == "__main__":
    BASES = "ACGT"
    d = np.load("data/tier0_seed0.npz", allow_pickle=False)
    pos, neg = d["seqs"][d["y"] == 1][:300], d["seqs"][d["y"] == 0][:300]

    for thr in (1e-4, 1e-3, 1e-2):
        hp, _, _ = scan(pos, threshold=thr)
        hn, _, _ = scan(neg, threshold=thr)
        print(f"threshold {thr:<7g}  bound {hp.mean():6.1%}   unbound {hn.mean():6.1%}")

    # Check the coordinates: every hit should spell the consensus.
    _, _, hits = scan(pos[:200])
    comp = {0: 3, 1: 2, 2: 1, 3: 0}
    print("\nverifying hit coordinates (first 5):")
    for _, r in hits.head(5).iterrows():
        sub = pos[int(r["sequence_name"])][int(r["start"]):int(r["end"])]
        fwd = "".join(BASES[b] for b in sub)
        rev = "".join(BASES[comp[b]] for b in sub[::-1])
        shown = fwd if r["strand"] == "+" else rev
        print(f"  seq {int(r['sequence_name']):3d} {int(r['start'])}-{int(r['end'])} "
              f"{r['strand']} -> {shown}  (consensus TGATAAG)")
