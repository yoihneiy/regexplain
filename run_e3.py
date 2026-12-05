"""E3: DiCE gradient vs DiCE genetic vs greedy (handout Sections 5 and 7.2).

Takes test sequences the model calls negative and makes counterfactuals it
calls positive, with all three methods on the same inputs and the same
editable window. Prints the Section 7.2 table and writes alignments.

    python run_e3.py --n-queries 30 --k 4

The question: do the counterfactuals create the motif, or just noise the
model happens to like?
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import dice_ml
from attribution import predict
from dice_setup import (BASES, build_data, editable_columns, genetic_model,
                        gradient_model, seqs_to_frame)
from greedy import greedy_counterfactual
from model import DeepBindCNN
from motif_scan import scan
from tier1_loader import onehot


def load_net(path):
    net = DeepBindCNN()
    net.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
    net.eval()
    return net


def gc_content(seqs):
    """Fraction of G or C. C=1, G=2 in our encoding."""
    return ((seqs == 1) | (seqs == 2)).mean(axis=1)


def frame_to_int(frame, cols):
    """DiCE's letter DataFrame -> (m, L) int8 array."""
    # SUBOPTIMAL: loops over every cell. At most 4 rows per query.
    return np.array([[BASES.index(c) for c in row] for row in frame[cols].values],
                    dtype=np.int8)


# Each method returns a list, one entry per query, of (m, L) arrays.

def run_dice(explainer, qdf, cols, k, mutable, **kw):
    out = []
    res = explainer.generate_counterfactuals(qdf, total_CFs=k, desired_class=1,
                                             features_to_vary=mutable, **kw)
    for e in res.cf_examples_list:
        df = e.final_cfs_df
        if df is None or len(df) == 0:
            out.append(np.zeros((0, len(cols)), dtype=np.int8))
        else:
            out.append(frame_to_int(df, cols))
    return out


def run_greedy(net, seqs, editable, k):
    out = []
    for i in range(len(seqs)):
        rows = [greedy_counterfactual(net, seqs[i], editable, first_choice=j)[0]
                for j in range(k)]
        out.append(np.stack(rows))
    return out


def score_method(name, cf_lists, seqs, net, net2, seconds, k):
    """The Section 7.2 row for one method."""
    all_cfs, all_orig, all_edits, per_query_div = [], [], [], []

    for i, cfs in enumerate(cf_lists):
        if len(cfs) == 0:
            per_query_div.append(np.nan)
            continue
        all_cfs.append(cfs)
        all_orig.append(np.repeat(seqs[i][None, :], len(cfs), axis=0))
        all_edits.append((cfs != seqs[i]).sum(axis=1))

        # Diversity: mean pairwise Hamming among this query's answers.
        if len(cfs) > 1:
            pairs = [(cfs[a] != cfs[b]).sum()
                     for a in range(len(cfs)) for b in range(a + 1, len(cfs))]
            per_query_div.append(float(np.mean(pairs)))
        else:
            per_query_div.append(0.0)

    cfs = np.concatenate(all_cfs)
    orig = np.concatenate(all_orig)
    edits = np.concatenate(all_edits)
    L = seqs.shape[1]

    p1 = predict(net, onehot(cfs))
    valid = p1 >= 0.5

    # DiCE can return duplicates, which should not count as k.
    uniq = len({row.tobytes() for row in cfs})

    # Motif creation, counted only where the original had no hit.
    orig_hit, orig_p, _ = scan(orig[valid])
    cf_hit, cf_p, _ = scan(cfs[valid])
    eligible = ~orig_hit
    created = cf_hit & eligible

    p2 = predict(net2, onehot(cfs))

    return {
        "method": name,
        "n_counterfactuals": int(len(cfs)),
        "n_unique": int(uniq),
        "pct_valid": float(100.0 * valid.mean()),
        "sparsity_median_edits": float(np.median(edits)),
        "sparsity_q1": float(np.percentile(edits, 25)),
        "sparsity_q3": float(np.percentile(edits, 75)),
        "window_fraction": float(np.median(edits) / 41.0),
        "normalized_hamming": float(np.median(edits) / L),
        "proximity": float(1.0 - np.median(edits) / L),
        "gc_change": float(np.mean(gc_content(cfs) - gc_content(orig))),
        "diversity_mean_pairwise_hamming": float(np.nanmean(per_query_div)),
        "motif_creation_rate": float(created.sum() / eligible.sum()) if eligible.any() else float("nan"),
        "motif_created": int(created.sum()),
        "motif_eligible": int(eligible.sum()),
        "median_best_p_original": float(np.median(orig_p[eligible])) if eligible.any() else float("nan"),
        "median_best_p_counterfactual": float(np.median(cf_p[eligible])) if eligible.any() else float("nan"),
        "transferability": float((p2[valid] >= 0.5).mean()),
        "seconds_per_query": float(seconds / len(seqs)),
    }


def alignment_block(qi, orig, cf, net, net2, lo=28, hi=74):
    """One alignment with edits and new FIMO hits marked."""
    s_o = "".join(BASES[b] for b in orig)
    s_c = "".join(BASES[b] for b in cf)
    p_o = float(predict(net, onehot(orig[None, :]))[0])
    p_c = float(predict(net, onehot(cf[None, :]))[0])
    p_2 = float(predict(net2, onehot(cf[None, :]))[0])
    n_edits = int((orig != cf).sum())

    lines = [f"query #{qi}  edits={n_edits}  P(bound): {p_o:.3f} -> {p_c:.3f}  "
             f"second model: {p_2:.3f}"]

    ruler = [" "] * (hi - lo)
    for tick in range(lo, hi):
        if tick % 10 == 0:
            label = str(tick)
            for j, ch in enumerate(label):
                if tick - lo + j < len(ruler):
                    ruler[tick - lo + j] = ch
    lines.append("pos       " + "".join(ruler))
    lines.append("original  " + s_o[lo:hi])
    lines.append("counterf  " + s_c[lo:hi])
    lines.append("edits     " + "".join("^" if orig[p] != cf[p] else " "
                                        for p in range(lo, hi)))

    # Hits in the counterfactual that the original did not have.
    _, _, h_o = scan(orig[None, :])
    _, _, h_c = scan(cf[None, :])
    old = {(int(r["start"]), int(r["end"])) for _, r in h_o.iterrows()}
    bar = [" "] * (hi - lo)
    notes = []
    for _, r in h_c.iterrows():
        a, b = int(r["start"]), int(r["end"])
        if (a, b) in old:
            continue
        for p in range(max(a, lo), min(b, hi)):
            bar[p - lo] = "-"
        if lo <= a < hi:
            bar[a - lo] = "["
        if lo < b <= hi:
            bar[b - 1 - lo] = "]"
        notes.append(f"          created {s_c[a:b]} at {a}-{b}, "
                     f"p = {float(r['p-value']):.1e}")
    lines.append("FIMO hit  " + "".join(bar))
    lines.extend(notes if notes else
                 ["          (no new FIMO hit: label flipped without building "
                  "anything recognizable)"])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tier0_seed0.npz")
    ap.add_argument("--ckpt", default="checkpoints/tier0_seed0.pt")
    ap.add_argument("--ckpt2", default="checkpoints/tier0_seed1.pt")
    ap.add_argument("--n-queries", type=int, default=30)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--n-background", type=int, default=2000)
    ap.add_argument("--window", type=int, nargs=2, default=[30, 71])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results")
    ap.add_argument("--tag", default="tier0")
    args = ap.parse_args()

    os.makedirs(args.results, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    net, net2 = load_net(args.ckpt), load_net(args.ckpt2)
    d = np.load(args.data, allow_pickle=False)

    # Describe the feature space to DiCE using training sequences.
    bg = rng.choice(np.where(d["split"] == "train")[0],
                    size=args.n_background, replace=False)
    data, df, cols = build_data(d["seqs"][bg], d["y"][bg])

    # Queries: test sequences the model scores negative.
    cand = np.where((d["split"] == "test") & (d["y"] == 0))[0]
    cand = cand[predict(net, onehot(d["seqs"][cand])) < 0.5]
    qseqs = d["seqs"][rng.choice(cand, size=args.n_queries, replace=False)]
    qdf = seqs_to_frame(qseqs, cols=cols)
    print(f"{len(qseqs)} queries, mean P(bound) "
          f"{predict(net, onehot(qseqs)).mean():.3f}")

    lo, hi = args.window
    mutable = editable_columns(lo, hi)
    editable = np.arange(lo, hi)
    print(f"editable window {lo}-{hi - 1} ({len(mutable)} positions)\n")

    results, store = [], {}

    # Greedy first: it is fast, so a later crash still leaves output.
    t0 = time.time()
    cf_greedy = run_greedy(net, qseqs, editable, args.k)
    results.append(score_method("greedy", cf_greedy, qseqs, net, net2,
                                time.time() - t0, args.k))
    store["greedy"] = cf_greedy
    print(f"greedy done in {time.time() - t0:.1f}s")

    t0 = time.time()
    exp_gen = dice_ml.Dice(data, genetic_model(net), method="genetic")
    cf_gen = run_dice(exp_gen, qdf, cols, args.k, mutable, proximity_weight=0.0)
    results.append(score_method("dice_genetic", cf_gen, qseqs, net, net2,
                                time.time() - t0, args.k))
    store["dice_genetic"] = cf_gen
    print(f"dice_genetic done in {time.time() - t0:.1f}s")

    t0 = time.time()
    exp_grad = dice_ml.Dice(data, gradient_model(net, data, df), method="gradient")
    cf_grad = run_dice(exp_grad, qdf, cols, args.k, mutable)
    results.append(score_method("dice_gradient", cf_grad, qseqs, net, net2,
                                time.time() - t0, args.k))
    store["dice_gradient"] = cf_grad
    print(f"dice_gradient done in {time.time() - t0:.1f}s\n")

    order = ["dice_gradient", "dice_genetic", "greedy"]
    results.sort(key=lambda r: order.index(r["method"]))
    rows = [
        ("% valid CFs", "pct_valid", "{:.0f}"),
        ("sparsity, median edits", "sparsity_median_edits", "{:.0f}"),
        ("fraction of window rewritten", "window_fraction", "{:.0%}"),
        ("diversity, mean pairwise H", "diversity_mean_pairwise_hamming", "{:.1f}"),
        ("motif creation rate", "motif_creation_rate", "{:.0%}"),
        ("transferability", "transferability", "{:.0%}"),
        ("seconds per query", "seconds_per_query", "{:.2f}"),
    ]
    print(f"{'Metric':32s}" + "".join(f"{r['method']:>15s}" for r in results))
    for label, key, fmt in rows:
        print(f"{label:32s}" +
              "".join(f"{fmt.format(r[key]):>15s}" for r in results))

    # Alignments, picked at random (handout Section 12: no cherry-picking).
    path = f"{args.results}/e3_alignments_{args.tag}.txt"
    with open(path, "w") as fh:
        for method in order:
            fh.write(f"{'=' * 72}\n{method}\n{'=' * 72}\n\n")
            picks = rng.choice(len(qseqs), size=min(4, len(qseqs)), replace=False)
            for qi in picks:
                cfs = store[method][qi]
                if len(cfs) == 0:
                    fh.write(f"query #{qi}: no counterfactuals returned\n\n")
                    continue
                fh.write(alignment_block(int(qi), qseqs[qi], cfs[0], net, net2)
                         + "\n\n")

    # Save counterfactuals for E4.
    padded = {}
    for method, lists in store.items():
        arr = np.full((len(qseqs), args.k, qseqs.shape[1]), -1, dtype=np.int8)
        for i, c in enumerate(lists):
            arr[i, :len(c)] = c[:args.k]
        padded[method] = arr
    np.savez_compressed(f"{args.results}/e3_counterfactuals_{args.tag}.npz",
                        queries=qseqs, editable=editable, **padded)

    with open(f"{args.results}/e3_metrics_{args.tag}.json", "w") as fh:
        json.dump({"window": [lo, hi], "k": args.k,
                   "n_queries": len(qseqs), "seed": args.seed,
                   "methods": results}, fh, indent=2)
    print(f"\nwrote {args.results}/e3_metrics_{args.tag}.json, "
          f"counterfactuals and alignments")


if __name__ == "__main__":
    main()
