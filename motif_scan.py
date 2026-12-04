"""FIMO scanning via memelite: the independent answer key (handout Section 1.3).

The point of this module is that your CNN never sees the PWM and FIMO never
sees your CNN. "The counterfactual created a FIMO hit that the original did
not have" is therefore an external check on whether an explanation was right,
not the model grading its own homework.

A CAVEAT SPECIFIC TO TIER 0, which belongs in your report: on Tier 0 the
matrix that generated the data, the signal the CNN learned and the matrix
FIMO scans with are all the same matrix, so the check is not independent of
anything. Only Tier 1 makes the independence argument honestly, because there
the answer key is JASPAR's curated CTCF matrix and the data is real ChIP-seq.

    python motif_scan.py      # self-test against known embedded motifs
"""
import numpy as np
from memelite import fimo

from motif import GATA1_PFM
from tier1_loader import onehot

# memelite's default, and the threshold the handout specifies (Section 7.2).
DEFAULT_THRESHOLD = 1e-4


def scan(seqs, pfm=GATA1_PFM, threshold=DEFAULT_THRESHOLD, name="GATA1"):
    """Scan sequences for a motif.

    seqs: (n, L) int array, A,C,G,T = 0,1,2,3
    pfm:  (w, 4) position frequency matrix, ACGT column order

    Returns (has_hit, best_pvalue, hits):
      has_hit      (n,) bool, True if any hit passed the threshold
      best_pvalue  (n,) float, smallest p-value per sequence (1.0 if no hit)
      hits         the raw DataFrame, for annotating alignments
    """
    # memelite wants (4, w) and takes probabilities, applying the log itself.
    motifs = {name: np.ascontiguousarray(pfm.T, dtype=np.float64)}

    # dim=0 returns one DataFrame per motif covering all sequences, with a
    # sequence_name column indexing back into the input. (dim=1 silently drops
    # sequences that have no hits, which loses the mapping.)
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
    """The ground-truth metric: hits created that were not there before.

    Returns a dict with the creation rate and the p-value improvement, both
    computed only over sequences whose ORIGINAL had no hit (creating a motif
    where one already existed is not evidence of anything).
    """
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

    # Verify the coordinate convention: every reported hit should spell a
    # sequence close to the consensus on one strand or the other.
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
