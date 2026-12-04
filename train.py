"""Train the CNN and report E1 metrics (handout Section 5, E1).

    python train.py --data data/tier0_seed0.npz --seed 0 --out checkpoints/tier0_seed0.pt
    python train.py --data data/tier0_seed1.npz --seed 1 --out checkpoints/tier0_seed1.pt

Reference run targets (handout Section 7.4): Tier 0 test AUROC ~0.95,
AUPRC ~0.96. If you are below 0.85, check the motif's information content
before touching the architecture.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

from model import DeepBindCNN, count_parameters
from tier1_loader import onehot   # reuse the supplied helper; ACGT channel order


def load_tier0(path):
    """Read a tier0 npz into {split: (X_onehot_tensor, y_array)}."""
    d = np.load(path, allow_pickle=False)
    seqs, y, split = d["seqs"], d["y"], d["split"]
    out = {}
    for name in ("train", "val", "test"):
        m = split == name
        # SUBOPTIMAL: one-hot the entire split up front and hold it in memory.
        # 10k x 4 x 101 float32 is ~16 MB so this is fine here, but it is 32x
        # the memory of the int8 original. See walkthrough.
        out[name] = (torch.from_numpy(onehot(seqs[m])), y[m])
    return out


def predict(net, X, batch_size=512):
    """Predicted probabilities for every row of X."""
    net.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            chunks.append(torch.sigmoid(net(X[i:i + batch_size])).squeeze(1))
    return torch.cat(chunks).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tier0_seed0.npz")
    ap.add_argument("--out", default="checkpoints/tier0_seed0.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = load_tier0(args.data)
    Xtr, ytr = data["train"]
    ytr_t = torch.from_numpy(ytr).unsqueeze(1)

    net = DeepBindCNN()
    print(f"model parameters {count_parameters(net):,}")
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    best_val, best_state = -1.0, None
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        net.train()
        # SUBOPTIMAL: hand-rolled batching by index slicing, no DataLoader.
        order = rng.permutation(len(Xtr))
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(net(Xtr[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        Xva, yva = data["val"]
        val_auroc = roc_auc_score(yva, predict(net, Xva))
        print(f"epoch {epoch:2d}  train loss {total / len(order):.4f}  "
              f"val AUROC {val_auroc:.4f}")

        # Keep the best-on-validation weights rather than the last epoch's.
        if val_auroc > best_val:
            best_val = val_auroc
            best_state = {k: v.clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    print(f"\ntrained in {time.time() - t0:.1f}s, best val AUROC {best_val:.4f}")

    Xte, yte = data["test"]
    p = predict(net, Xte)
    metrics = {
        "data": args.data,
        "seed": args.seed,
        "val_auroc": float(best_val),
        "test_auroc": float(roc_auc_score(yte, p)),
        "test_auprc": float(average_precision_score(yte, p)),
    }
    print(f"TEST AUROC {metrics['test_auroc']:.4f}   "
          f"AUPRC {metrics['test_auprc']:.4f}")
    if metrics["test_auroc"] < 0.85:
        print("WARNING: below 0.85 -- check the motif's information content "
              "before changing the architecture (handout Section 7.4)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "metrics": metrics}, args.out)
    with open(args.out.replace(".pt", "_metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
