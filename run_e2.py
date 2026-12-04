"""E2: ISM versus DeepLIFT (handout Section 5, E2 and Section 7.1).

Runs both attribution methods on the same test sequences and reports the five
things E2 asks for:
  1. ground-truth recovery  per-nucleotide AUPRC against the embedded mask
  2. agreement              per-sequence Spearman, as a distribution
  3. deletion curve         with a random-position control
  4. reference sensitivity  shuffled vs uniform DeepLIFT baseline
  5. one logo figure        of a randomly chosen bound sequence

    python run_e2.py --data data/tier0_seed0.npz --ckpt checkpoints/tier0_seed0.pt

Reference run (handout 7.4): ISM AUPRC 0.47, DeepLIFT 0.68, random 0.14;
deletion AUC 0.35 / 0.40 / 0.62; Spearman 0.57 (IQR 0.47-0.65).
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")          # no display on a headless run
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from attribution import deeplift, ism, predict
from dinuc import dinuc_shuffle
from model import DeepBindCNN
from tier1_loader import onehot

BASES = "ACGT"


def load_everything(data_path, ckpt_path, n_seqs, seed):
    d = np.load(data_path, allow_pickle=False)
    test = d["split"] == "test"

    # Positives only. The motif mask is all-zero on negatives, so including
    # them would just pad the AUPRC denominator with trivially correct zeros
    # and make the number depend on the class balance instead of the method.
    keep = test & (d["y"] == 1.0)
    idx = np.where(keep)[0]
    rng = np.random.default_rng(seed)
    idx = rng.choice(idx, size=min(n_seqs, len(idx)), replace=False)

    net = DeepBindCNN()
    net.load_state_dict(torch.load(ckpt_path, weights_only=True)["state_dict"])
    net.eval()
    return net, d["seqs"][idx], d["mask"][idx]


def deletion_curve(net, seqs, importance, rng, fractions, random_order=False):
    """Mean predicted probability as top-scoring positions are destroyed.

    Positions are replaced with the corresponding base from a dinucleotide
    shuffle of the same sequence, so base composition is preserved and only
    the arrangement is destroyed. A good attribution method puts the positions
    that matter first, so its curve falls fastest: LOWER area is better.
    """
    n, L = seqs.shape
    means = []
    for frac in fractions:
        k = int(round(frac * L))
        mutated = seqs.copy()
        # SUBOPTIMAL: re-shuffles the background for every value of k rather
        # than once per sequence. More RNG churn, but it keeps each point on
        # the curve independent. See walkthrough.
        for i in range(n):
            if k == 0:
                continue
            if random_order:
                pos = rng.choice(L, size=k, replace=False)
            else:
                pos = np.argsort(-importance[i])[:k]
            mutated[i, pos] = dinuc_shuffle(seqs[i], rng)[pos]
        means.append(float(predict(net, onehot(mutated)).mean()))
    return means


def pooled_auprc(importance, mask):
    """Per-nucleotide AUPRC of |attribution| against the ground-truth mask."""
    return float(average_precision_score(mask.ravel(), np.abs(importance).ravel()))


def per_sequence_spearman(a, b):
    rhos = [spearmanr(a[i], b[i]).statistic for i in range(len(a))]
    return np.array(rhos, dtype=float)


def iqr_line(name, values):
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return f"{name:28s} median {med:.3f}  IQR {q1:.3f} to {q3:.3f}"


def logo_figure(seq, attrs, mask, path, title):
    """Sequence logo with letter heights scaled by attribution."""
    import logomaker
    import pandas as pd

    # Show only the attribution of the base actually present: attrs * one-hot.
    oh = onehot(seq[None, :])[0]
    heights = (attrs * oh).T                       # (L, 4)
    df = pd.DataFrame(heights, columns=list(BASES))

    fig, ax = plt.subplots(figsize=(16, 2.6))
    logomaker.Logo(df, ax=ax, color_scheme="classic")
    ax.set_xlabel("position (bp)")
    ax.set_ylabel("DeepLIFT")
    ax.set_title(title, fontsize=10)

    # Mark the true embedded motif locations underneath.
    ymin = ax.get_ylim()[0]
    runs, start = [], None
    for p, m in enumerate(np.append(mask, False)):
        if m and start is None:
            start = p
        elif not m and start is not None:
            runs.append((start, p - 1))
            start = None
    for a, b in runs:
        ax.plot([a - 0.5, b + 0.5], [ymin, ymin], lw=4, color="crimson",
                solid_capstyle="butt", clip_on=False)
    ax.text(0.995, 0.03, "red bar = true GATA1 instance", transform=ax.transAxes,
            ha="right", color="crimson", fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tier0_seed0.npz")
    ap.add_argument("--ckpt", default="checkpoints/tier0_seed0.pt")
    ap.add_argument("--n-seqs", type=int, default=200)
    ap.add_argument("--n-refs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()

    os.makedirs(args.results, exist_ok=True)
    os.makedirs(args.figures, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    net, seqs, mask = load_everything(args.data, args.ckpt, args.n_seqs, args.seed)
    n, L = seqs.shape
    print(f"{n} bound test sequences, {L} bp, "
          f"{100 * mask.mean():.1f}% of nucleotides are motif\n")

    t0 = time.time()
    ism_attrs, ism_imp = ism(net, seqs)
    t_ism = (time.time() - t0) / n

    t0 = time.time()
    dl_attrs, dl_imp = deeplift(net, seqs, "shuffle", rng, args.n_refs)
    t_dl = (time.time() - t0) / n

    _, dl_uni_imp = deeplift(net, seqs, "uniform")

    # ---- 1. ground-truth recovery -------------------------------------
    random_imp = rng.standard_normal(size=(n, L))
    auprc = {
        "ism": pooled_auprc(ism_imp, mask),
        "deeplift_shuffled_ref": pooled_auprc(dl_imp, mask),
        "deeplift_uniform_ref": pooled_auprc(dl_uni_imp, mask),
        "random": pooled_auprc(random_imp, mask),
    }

    # ---- 2. agreement --------------------------------------------------
    agree = per_sequence_spearman(ism_imp, dl_imp)

    # ---- 3. deletion curves -------------------------------------------
    fractions = np.arange(0, 0.55, 0.05)
    curves = {
        "ism": deletion_curve(net, seqs, ism_imp, rng, fractions),
        "deeplift": deletion_curve(net, seqs, dl_imp, rng, fractions),
        "random": deletion_curve(net, seqs, ism_imp, rng, fractions,
                                 random_order=True),
    }
    # Normalised area: mean probability across the sweep. Lower is better.
    del_auc = {k: float(np.trapezoid(v, fractions) / (fractions[-1] - fractions[0]))
               for k, v in curves.items()}

    # ---- 4. reference sensitivity --------------------------------------
    ref_sens = per_sequence_spearman(dl_imp, dl_uni_imp)

    # ---- report --------------------------------------------------------
    print(f"{'':28s} {'ISM':>8s} {'DeepLIFT':>10s} {'random':>8s}")
    print(f"{'motif AUPRC':28s} {auprc['ism']:8.3f} "
          f"{auprc['deeplift_shuffled_ref']:10.3f} {auprc['random']:8.3f}")
    print(f"{'deletion AUC (lower better)':28s} {del_auc['ism']:8.3f} "
          f"{del_auc['deeplift']:10.3f} {del_auc['random']:8.3f}")
    print(f"{'seconds per sequence':28s} {t_ism:8.3f} {t_dl:10.3f} {'-':>8s}")
    print()
    print(iqr_line("Spearman, DeepLIFT vs ISM", agree))
    print(iqr_line("Reference sensitivity", ref_sens))
    print(f"{'AUPRC, uniform reference':28s} "
          f"{auprc['deeplift_uniform_ref']:.3f}  "
          f"(shuffled: {auprc['deeplift_shuffled_ref']:.3f})")

    # ---- figures -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for key, label in [("ism", "ISM"), ("deeplift", "DeepLIFT"),
                       ("random", "random control")]:
        ax.plot(fractions, curves[key], marker="o", ms=4, label=label,
                ls="--" if key == "random" else "-")
    ax.set_xlabel("fraction of positions replaced by shuffled background")
    ax.set_ylabel("mean P(bound)")
    ax.set_title("Deletion curve (steeper = better attribution)", fontsize=10)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.figures}/e2_deletion_curve.png", dpi=150)
    plt.close(fig)

    # Randomly chosen, NOT cherry-picked (handout Section 12).
    pick = int(rng.integers(n))
    logo_figure(seqs[pick], dl_attrs[pick], mask[pick],
                f"{args.figures}/e2_logo_example.png",
                f"DeepLIFT attribution, randomly chosen bound test sequence "
                f"(index {pick})")

    results = {
        "n_sequences": int(n), "n_refs": args.n_refs, "seed": args.seed,
        "motif_auprc": auprc,
        "deletion_auc": del_auc,
        "deletion_curves": {k: v for k, v in curves.items()},
        "deletion_fractions": fractions.tolist(),
        "spearman_ism_vs_deeplift": {
            "median": float(np.median(agree)),
            "q1": float(np.percentile(agree, 25)),
            "q3": float(np.percentile(agree, 75)),
        },
        "reference_sensitivity": {
            "median": float(np.median(ref_sens)),
            "q1": float(np.percentile(ref_sens, 25)),
            "q3": float(np.percentile(ref_sens, 75)),
        },
        "seconds_per_sequence": {"ism": t_ism, "deeplift": t_dl},
        "example_figure_index": pick,
    }
    with open(f"{args.results}/e2_metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nwrote {args.results}/e2_metrics.json and 2 figures "
          f"in {args.figures}/")


if __name__ == "__main__":
    main()
