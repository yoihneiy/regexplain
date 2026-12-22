"""E4: where xAI and cAI meet (handout Section 5, E4).

Two analyses, both using the counterfactuals E3 already saved.

  Part A, edit-attribution overlap. Do the edited positions land on the
  high-attribution positions? precision@k and recall@k with a random
  control. Cheap: no new search.

  Part B, necessity and sufficiency, using the handout's definitions.
  Both need the counterfactual search re-run under a constraint.
    necessity of S    let ONLY S change. What fraction of inputs still
                      give a valid counterfactual?
    sufficiency of S  freeze S at its original bases, let the rest move.
                      What fraction of counterfactuals does that destroy?

    python run_e4.py --methods greedy dice_genetic dice_gradient

Part B is the slow one, so each method's results are written out as soon
as that method finishes.
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")          # no screen needed
import numpy as np
import torch

import dice_ml
from attribution import deeplift, ism, predict
from dice_setup import (build_data, genetic_model, gradient_model,
                        seqs_to_frame)
from greedy import greedy_counterfactual
from model import DeepBindCNN
from tier1_loader import onehot

METHODS = ["dice_gradient", "dice_genetic", "greedy"]
ATTRS = ["ism", "deeplift", "random"]


def load_net(path):
    net = DeepBindCNN()
    net.load_state_dict(torch.load(path, weights_only=True)["state_dict"])
    net.eval()
    return net


def topk_positions(importance, editable, k, rng=None):
    """The k window positions with the largest |attribution|.

    Ranking happens inside the editable window only. No method was allowed
    to edit outside it, so scoring those positions would punish every
    method for something it could not do.

    importance=None means the random control.
    """
    if importance is None:
        return np.sort(rng.choice(editable, size=k, replace=False))

    # Magnitude, matching E2. Sign is a trap here: the queries are
    # negatives, so nearly every single-base change raises P(bound) and the
    # raw scores are almost all one sign.
    scores = np.abs(importance[editable])

    # SUBOPTIMAL: sorts all 41 window positions to read off the first k.
    # np.argpartition is linear. 41 entries, so the sort costs nothing.
    return np.sort(editable[np.argsort(-scores)[:k]])


# ------------------------------------------------------------------ part A

def overlap_scores(queries, cfs, editable, importance, k, rng):
    """precision@k and recall@k of edited positions against the top-k.

    precision is normalised by min(number of edits, k), not by k. This is
    the handout's definition and it matters. Dividing by k alone caps a
    2-edit counterfactual at 2/k however good it is, so a sparse method
    looks bad for being sparse. Dividing by min(edits, k) asks the real
    question: of the overlap that was achievable, how much happened?
    """
    prec, rec = [], []
    for i in range(len(queries)):
        for j in range(cfs.shape[1]):
            cf = cfs[i, j]
            if cf[0] < 0:
                continue
            edited = np.where(queries[i] != cf)[0]
            if len(edited) == 0:
                continue
            imp = None if importance is None else importance[i]
            top = topk_positions(imp, editable, k, rng)
            hits = len(np.intersect1d(edited, top))
            prec.append(hits / min(len(edited), k))
            rec.append(hits / len(edited))
    if not prec:
        return None
    return {
        "n": len(prec),
        "precision_at_k": float(np.mean(prec)),
        "recall_at_k": float(np.mean(rec)),
    }


# ------------------------------------------------------------------ part B

def greedy_valid(net, seq, allowed, threshold=0.5):
    """Can greedy flip this sequence editing only `allowed`?"""
    if len(allowed) == 0:
        return False
    cf, _, p = greedy_counterfactual(net, seq, np.asarray(allowed),
                                     threshold=threshold,
                                     max_edits=len(allowed))
    return bool(p >= threshold)


def dice_valid(net, explainer, row_df, cols, allowed, total_cfs=1,
               extra_kw=None, errors=None):
    """Can DiCE flip this sequence editing only `allowed`?

    We re-check the answer with the model instead of trusting DiCE's own
    label. DiCE sometimes returns a row that does not actually flip.

    extra_kw carries proximity_weight=0.0 for the genetic method. That
    argument is not optional. Without it every genetic call dies with
    "cannot reshape array of size 0 into shape (0)" before it searches
    anything, which looks exactly like "found no counterfactual".
    """
    if len(allowed) == 0:
        return False
    vary = [f"p{int(i):03d}" for i in allowed]
    try:
        res = explainer.generate_counterfactuals(
            row_df, total_CFs=total_cfs, desired_class=1,
            features_to_vary=vary, **(extra_kw or {}))
    except Exception as e:
        # Record it. A silent except here hid a broken argument once.
        if errors is not None:
            errors.append(f"{type(e).__name__}: {e}")
        return False
    df = res.cf_examples_list[0].final_cfs_df
    if df is None or len(df) == 0:
        return False

    # SUBOPTIMAL: rebuilds the int array one cell at a time. At most 4
    # rows per call, so the forward pass dominates anyway.
    from dice_setup import BASES
    arr = np.array([[BASES.index(c) for c in r] for r in df[cols].values],
                   dtype=np.int8)
    return bool((predict(net, onehot(arr)) >= 0.5).any())


def run_part_b(method, net, queries, editable, importances, ks, rng,
               explainers, qdf, cols, total_cfs):
    """Necessity and sufficiency for one counterfactual method."""
    out = {}
    window = set(int(p) for p in editable)
    errors = []

    # The genetic method needs this. See dice_valid.
    extra = {"proximity_weight": 0.0} if method == "dice_genetic" else {}

    for k in ks:
        for aname in ATTRS:
            imp = importances[aname]
            nec_ok, suf_ok = [], []

            for i in range(len(queries)):
                S = topk_positions(None if imp is None else imp[i],
                                   editable, k, rng)
                rest = np.array(sorted(window - set(int(p) for p in S)))

                if method == "greedy":
                    nec = greedy_valid(net, queries[i], S)
                    suf = greedy_valid(net, queries[i], rest)
                else:
                    row = qdf.iloc[[i]]
                    exp = explainers[method]
                    nec = dice_valid(net, exp, row, cols, S, total_cfs,
                                     extra, errors)
                    suf = dice_valid(net, exp, row, cols, rest, total_cfs,
                                     extra, errors)

                nec_ok.append(nec)
                suf_ok.append(suf)

            nec_ok = np.array(nec_ok)
            suf_ok = np.array(suf_ok)
            out[f"k{k}|{aname}"] = {
                "n_queries": int(len(nec_ok)),
                # Necessity: only S may change, and a valid CF still appears.
                "necessity_rate": float(nec_ok.mean()),
                # Sufficiency: S frozen. The freeze "destroys" a
                # counterfactual when no valid one can be found without S.
                "sufficiency_rate": float(1.0 - suf_ok.mean()),
                "still_flips_with_S_frozen": float(suf_ok.mean()),
            }
            print(f"    k={k:<3d} {aname:<9s} necessity "
                  f"{nec_ok.mean():6.0%}   sufficiency "
                  f"{1 - suf_ok.mean():6.0%}", flush=True)

    if errors:
        # Loud on purpose. An all-zero necessity row almost always means
        # the search never ran, not that it ran and failed.
        print(f"    WARNING: {len(errors)} search calls raised. "
              f"First: {errors[0][:90]}", flush=True)
        out["n_errors"] = len(errors)
        out["first_error"] = errors[0][:200]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfs", default="results/e3_counterfactuals_tier0.npz")
    ap.add_argument("--data", default="data/tier0_seed0.npz")
    ap.add_argument("--ckpt", default="checkpoints/tier0_seed0.pt")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--ks", type=int, nargs="+", default=[5, 10])
    ap.add_argument("--total-cfs", type=int, default=1,
                    help="CFs per constrained DiCE call. The metric only "
                         "asks whether one valid CF exists, so 1 is enough "
                         "and it is much faster than 4.")
    ap.add_argument("--n-background", type=int, default=2000)
    ap.add_argument("--n-refs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1,
                    help="torch CPU threads. Keep this at 1. The model has "
                         "34k parameters and the counterfactual search runs "
                         "thousands of tiny forward passes, so the default "
                         "of 24 threads spends all its time synchronising: "
                         "measured 27 s per search call at 24 threads "
                         "against 2.0 s at 1.")
    ap.add_argument("--results", default="results")
    ap.add_argument("--tag", default="tier0")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)

    os.makedirs(args.results, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    net = load_net(args.ckpt)
    d = np.load(args.cfs, allow_pickle=False)
    queries, editable = d["queries"], d["editable"]
    n, L = queries.shape
    print(f"{n} queries, {L} bp, window {editable[0]}-{editable[-1]} "
          f"({len(editable)} positions)", flush=True)

    # SUBOPTIMAL: recomputes both attributions instead of loading E2's.
    # Unavoidable: E2 ran on bound sequences, these queries are unbound.
    _, imp_ism = ism(net, queries)
    _, imp_dl = deeplift(net, queries, "shuffle", rng, args.n_refs)
    importances = {"ism": imp_ism, "deeplift": imp_dl, "random": None}

    # ---- part A
    print("\npart A: edit-attribution overlap", flush=True)
    part_a = {}
    for k in args.ks:
        for m in METHODS:
            if m not in d.files:
                continue
            for a in ATTRS:
                r = overlap_scores(queries, d[m], editable,
                                   importances[a], k, rng)
                if r:
                    part_a[f"k{k}|{m}|{a}"] = r
    for k in args.ks:
        print(f"  top-{k}: {'method':<14s}{'attr':>10s}"
              f"{'precision@k':>13s}{'recall@k':>10s}")
        for m in METHODS:
            for a in ATTRS:
                r = part_a.get(f"k{k}|{m}|{a}")
                if r:
                    print(f"          {m:<14s}{a:>10s}"
                          f"{r['precision_at_k']:>13.3f}"
                          f"{r['recall_at_k']:>10.3f}")

    # ---- part B setup
    need_dice = any(m.startswith("dice") for m in args.methods)
    explainers, qdf, cols = {}, None, None
    if need_dice:
        dd = np.load(args.data, allow_pickle=False)
        bg = rng.choice(np.where(dd["split"] == "train")[0],
                        size=args.n_background, replace=False)
        data, df, cols = build_data(dd["seqs"][bg], dd["y"][bg])
        qdf = seqs_to_frame(queries, cols=cols)
        if "dice_genetic" in args.methods:
            explainers["dice_genetic"] = dice_ml.Dice(
                data, genetic_model(net), method="genetic")
        if "dice_gradient" in args.methods:
            explainers["dice_gradient"] = dice_ml.Dice(
                data, gradient_model(net, data, df), method="gradient")

    out_path = f"{args.results}/e4_metrics_{args.tag}.json"
    results = {"ks": args.ks, "seed": args.seed, "n_queries": int(n),
               "total_cfs_constrained": args.total_cfs,
               "window": [int(editable[0]), int(editable[-1]) + 1],
               "overlap": part_a, "necessity_sufficiency": {}}

    # ---- part B, one method at a time, saving as we go
    for m in args.methods:
        print(f"\npart B: {m}", flush=True)
        t0 = time.time()
        results["necessity_sufficiency"][m] = run_part_b(
            m, net, queries, editable, importances, args.ks, rng,
            explainers, qdf, cols, args.total_cfs)
        results["necessity_sufficiency"][m]["seconds"] = time.time() - t0
        print(f"  {m} done in {time.time() - t0:.0f}s", flush=True)

        # Write after every method so a slow one cannot lose the rest.
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"  wrote {out_path}", flush=True)

    print("\ndone", flush=True)


if __name__ == "__main__":
    main()
