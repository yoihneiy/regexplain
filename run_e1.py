"""E1 extras: is the model calibrated, and did layer 1 learn the motif?

train.py already reports AUROC and AUPRC. Those say the ranking is good but
not whether the probabilities mean anything, and not whether the model got
there for the right reason. Two things here:

  1. calibration   reliability diagram, Brier score, expected calibration
                   error. AUROC cannot see miscalibration at all: it only
                   looks at the order of the scores.
  2. filter logos  turn each first-layer filter into a PWM from the
                   sequences that fire it, then match those against GATA1.

    python run_e1.py --ckpt checkpoints/tier0_seed0.pt

A filter matching GATA1 is the cleanest evidence the CNN found the planted
motif and not some artifact of the simulation.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")          # no screen needed
import matplotlib.pyplot as plt
import numpy as np
import torch

from attribution import predict
from model import DeepBindCNN
from motif import BASES, GATA1_PFM, consensus
from tier1_loader import onehot

FILTER_WIDTH = 15


def load_net(path):
    net = DeepBindCNN()
    net.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
    net.eval()
    return net


# ---------------------------------------------------------------- calibration

def calibration(probs, labels, n_bins=10):
    """Reliability diagram numbers plus Brier and ECE.

    For each bin of predicted probability, compare the mean prediction with
    the fraction that are really positive. A perfect model sits on y = x.
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        # Last bin takes 1.0 as well, otherwise it falls off the end.
        sel = (probs >= lo) & (probs < hi) if b < n_bins - 1 else \
              (probs >= lo) & (probs <= hi)
        if not sel.any():
            rows.append({"bin_lo": float(lo), "bin_hi": float(hi), "n": 0,
                         "mean_pred": float("nan"),
                         "frac_positive": float("nan")})
            continue
        rows.append({"bin_lo": float(lo), "bin_hi": float(hi),
                     "n": int(sel.sum()),
                     "mean_pred": float(probs[sel].mean()),
                     "frac_positive": float(labels[sel].mean())})

    brier = float(np.mean((probs - labels) ** 2))
    # ECE: average gap between confidence and accuracy, weighted by bin size.
    ece = float(sum(r["n"] / len(probs) * abs(r["mean_pred"] - r["frac_positive"])
                    for r in rows if r["n"] > 0))
    return rows, brier, ece


# -------------------------------------------------------------- filter logos

def filter_activations(net, seqs, batch_size=512):
    """Post-ReLU conv1 output. Returns (n, n_filters, n_windows)."""
    X = torch.from_numpy(onehot(seqs))
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            outs.append(net.relu1(net.conv1(X[i:i + batch_size])))
    return torch.cat(outs).numpy()


def filters_to_pfms(acts, seqs, frac=0.5, min_sites=10):
    """Turn each filter into a PFM from the windows that fire it.

    The standard Basset recipe: take every 15 bp window whose activation is
    above half the filter's own maximum, stack them, count bases per column.
    Weight-based logos are easier but show what the filter would like in
    theory, not what it actually sees.

    Returns (pfms, n_sites), pfms shaped (n_filters, 15, 4) with NaN rows
    for filters that never fired enough.
    """
    n, n_filters, n_windows = acts.shape
    pfms = np.full((n_filters, FILTER_WIDTH, 4), np.nan)
    n_sites = np.zeros(n_filters, dtype=int)

    # SUBOPTIMAL: one pass to find each maximum, then a second pass to
    # collect sites. One pass could do both. The array is already in memory.
    maxima = acts.max(axis=(0, 2))

    for f in range(n_filters):
        if maxima[f] <= 0:
            continue
        si, wi = np.where(acts[:, f, :] >= frac * maxima[f])
        if len(si) < min_sites:
            n_sites[f] = len(si)
            continue

        # SUBOPTIMAL: builds the window stack with a Python loop. A strided
        # view would avoid the copy, but this is clearer and runs once.
        windows = np.stack([seqs[s, w:w + FILTER_WIDTH] for s, w in zip(si, wi)])

        counts = np.zeros((FILTER_WIDTH, 4))
        for b in range(4):
            counts[:, b] = (windows == b).sum(axis=0)
        pfms[f] = counts / counts.sum(axis=1, keepdims=True)
        n_sites[f] = len(si)

    return pfms, n_sites


def revcomp_pfm(pfm):
    """Reverse complement a PFM: flip positions and flip ACGT to TGCA."""
    return pfm[::-1, ::-1]


def best_match(pfm, target=GATA1_PFM):
    """Slide the 7 bp motif along the 15 bp filter, both strands.

    Score is Pearson correlation of the two 7x4 blocks. A crude Tomtom:
    good enough to say "this filter is the motif" and nothing finer.

    Returns (correlation, offset, strand).
    """
    w = target.shape[0]
    best = (-1.0, -1, "+")

    # SUBOPTIMAL: a Python loop over 9 offsets x 2 strands, recomputing the
    # correlation each time. 18 correlations of 28 numbers. Trivial.
    for strand, t in (("+", target), ("-", revcomp_pfm(target))):
        for off in range(FILTER_WIDTH - w + 1):
            block = pfm[off:off + w]
            r = np.corrcoef(block.ravel(), t.ravel())[0, 1]
            if r > best[0]:
                best = (float(r), off, strand)
    return best


def logo_grid(pfms, picks, matches, n_sites, path):
    """Logos for the best-matching filters, in bits."""
    import logomaker
    import pandas as pd

    rows = len(picks)
    fig, axes = plt.subplots(rows, 1, figsize=(5.5, 1.5 * rows))
    axes = np.atleast_1d(axes)

    for ax, f in zip(axes, picks):
        df = pd.DataFrame(pfms[f], columns=list(BASES))
        info = logomaker.transform_matrix(df, from_type="probability",
                                          to_type="information")
        logomaker.Logo(info, ax=ax, color_scheme="classic")
        r, off, strand = matches[f]
        ax.set_ylim(0, 2)
        ax.set_ylabel("bits", fontsize=8)
        ax.set_title(f"filter {f}:  r = {r:.2f} vs GATA1 "
                     f"({strand} strand, offset {off}),  {n_sites[f]} sites",
                     fontsize=8)
        ax.tick_params(labelsize=7)

    axes[-1].set_xlabel("position in filter (bp)", fontsize=8)
    fig.suptitle(f"First-layer filters vs GATA1 consensus "
                 f"{consensus()}", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tier0_seed0.npz")
    ap.add_argument("--ckpt", default="checkpoints/tier0_seed0.pt")
    ap.add_argument("--n-bins", type=int, default=10)
    ap.add_argument("--n-logos", type=int, default=4)
    ap.add_argument("--match-threshold", type=float, default=0.75)
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--tag", default="tier0")
    args = ap.parse_args()

    os.makedirs(args.results, exist_ok=True)
    os.makedirs(args.figures, exist_ok=True)

    net = load_net(args.ckpt)
    d = np.load(args.data, allow_pickle=False)
    test = d["split"] == "test"
    seqs, y = d["seqs"][test], d["y"][test]
    print(f"{len(seqs)} test sequences, {y.mean():.1%} positive")

    # ---- 1. calibration
    probs = predict(net, onehot(seqs))
    rows, brier, ece = calibration(probs, y, args.n_bins)
    print(f"\nBrier score {brier:.4f}   ECE {ece:.4f}")
    print(f"{'bin':>12s}{'n':>7s}{'mean pred':>12s}{'frac positive':>15s}")
    for r in rows:
        if r["n"] == 0:
            continue
        print(f"{r['bin_lo']:.1f}-{r['bin_hi']:.1f}".rjust(12) +
              f"{r['n']:>7d}{r['mean_pred']:>12.3f}{r['frac_positive']:>15.3f}")

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ok = [r for r in rows if r["n"] > 0]
    ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1, label="perfect")
    ax.plot([r["mean_pred"] for r in ok], [r["frac_positive"] for r in ok],
            marker="o", ms=5, color="tab:blue", label="model")
    ax.set_xlabel("mean predicted P(bound)")
    ax.set_ylabel("observed fraction bound")
    ax.set_title(f"Calibration on test set\nBrier {brier:.4f}, ECE {ece:.4f}",
                 fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.figures}/e1_calibration_{args.tag}.png", dpi=150)
    plt.close(fig)

    # ---- 2. filter logos
    acts = filter_activations(net, seqs)
    pfms, n_sites = filters_to_pfms(acts, seqs)

    matches, scores = {}, np.full(len(pfms), -1.0)
    for f in range(len(pfms)):
        if np.isnan(pfms[f]).any():
            matches[f] = (float("nan"), -1, "?")
            continue
        matches[f] = best_match(pfms[f])
        scores[f] = matches[f][0]

    usable = int((scores >= -1 + 1e-9).sum())
    hits = np.where(scores >= args.match_threshold)[0]
    order = np.argsort(-scores)
    picks = [int(f) for f in order[:args.n_logos]]

    print(f"\n{usable}/{len(pfms)} filters fired often enough to build a PWM")
    print("filters matching GATA1 at r >= " +
          "  ".join(f"{t}: {(scores >= t).sum()}"
                    for t in (0.5, 0.75, 0.9, 0.95, 0.99)))
    plus = sum(1 for f in np.where(scores >= 0.75)[0] if matches[f][2] == "+")
    print(f"of the {len(hits)} above {args.match_threshold}, "
          f"{plus} match on the + strand and {len(hits) - plus} on the -")
    print(f"\n{'filter':>8s}{'r':>8s}{'strand':>8s}{'offset':>8s}"
          f"{'sites':>8s}   consensus")
    for f in picks:
        r, off, strand = matches[f]
        cons = "".join(BASES[i] for i in pfms[f].argmax(axis=1))
        print(f"{f:>8d}{r:>8.3f}{strand:>8s}{off:>8d}{n_sites[f]:>8d}   {cons}")
    print(f"\nGATA1 consensus {consensus()}  (revcomp "
          f"{''.join(BASES[i] for i in revcomp_pfm(GATA1_PFM).argmax(axis=1))})")

    logo_grid(pfms, picks, matches, n_sites,
              f"{args.figures}/e1_filter_logos_{args.tag}.png")

    out = {
        "checkpoint": args.ckpt,
        "n_test": int(len(seqs)),
        "brier_score": brier,
        "expected_calibration_error": ece,
        "calibration_bins": rows,
        "n_filters": int(len(pfms)),
        "n_filters_usable": usable,
        "match_threshold": args.match_threshold,
        "n_filters_matching_gata1": int(len(hits)),
        # Counts at several cutoffs, so the headline does not depend on
        # one arbitrary threshold.
        "n_matching_at": {str(t): int((scores >= t).sum())
                          for t in (0.5, 0.75, 0.9, 0.95, 0.99)},
        "best_match_r": float(scores.max()),
        "n_best_strand_plus": int(sum(1 for f in np.where(scores >= 0.75)[0]
                                      if matches[f][2] == "+")),
        "top_filters": [
            {"filter": int(f), "r": matches[f][0], "offset": matches[f][1],
             "strand": matches[f][2], "n_sites": int(n_sites[f]),
             "consensus": "".join(BASES[i] for i in pfms[f].argmax(axis=1))}
            for f in picks
        ],
    }
    with open(f"{args.results}/e1_metrics_{args.tag}.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {args.results}/e1_metrics_{args.tag}.json and 2 figures")


if __name__ == "__main__":
    main()
