# RegExplain — COMP 565 Fall 2026 Final Project

Explaining a CNN that predicts transcription-factor binding from 101 bp of DNA,
with two attribution methods (ISM, DeepLIFT) and three counterfactual methods
(DiCE-gradient, DiCE-genetic, greedy), and then asking the question that
actually matters: **do the counterfactuals build the real motif, or do they
just find noise the model happens to like?**

Project description: `COMP565_Fall2026_Course_Project_RegExplain.pdf`.
Experiments E1–E4 are all implemented and run on Tier 0.

---

## Setup

**Python 3.13 is required.** This is not a preference. The pinned versions in
`requirements.txt` (`torch==2.14.1`, `numpy==2.4.4`, `pandas==3.0.2`,
`scikit-learn==1.8.0`, `scipy==1.17.1`) have no wheels for Python 3.15; pip
will refuse `torch==2.14.1` and offer 2.15.0 instead. Do not accept the newer
versions — `dice-ml` behaves differently across releases and Sections 4 and 6
of the handout describe the pinned one.

```bash
python3.13 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Verify all 11 pins match exactly before running anything:

```bash
pip freeze | grep -iE "torch|captum|dice-ml|memelite|numpy|pandas|scikit-learn|matplotlib|logomaker|scipy"
```

CPU only. No GPU is needed or used.

---

## Reproducing everything

Run in this order from the repository root. Total wall time is about **50
minutes**, essentially all of it E3.

```bash
# --- data: two independent simulated datasets -------------------  ~25 s
python simulate_tier0.py --seed 0 --out data/tier0_seed0.npz
python simulate_tier0.py --seed 1 --out data/tier0_seed1.npz

# --- models: seed 1 is the independent model used for transferability --  ~35 s
python train.py --data data/tier0_seed0.npz --out checkpoints/tier0_seed0.pt --seed 0
python train.py --data data/tier0_seed1.npz --out checkpoints/tier0_seed1.pt --seed 1

# --- E1: calibration and first-layer filter logos ---------------  ~20 s
python run_e1.py --ckpt checkpoints/tier0_seed0.pt

# --- E2: ISM vs DeepLIFT ----------------------------------------  ~10 s
python run_e2.py --data data/tier0_seed0.npz --ckpt checkpoints/tier0_seed0.pt

# --- E3: the three counterfactual methods -----------------------  ~45 min
python run_e3.py --n-queries 30 --k 4 --tag tier0

# --- E4: overlap (fast) + constrained re-search (slow) ----------
# Keep --threads 1. This box has 32 cores and torch defaults to 24 threads,
# but the model has 34k parameters and the search runs thousands of tiny
# forward passes, so most of that time goes on thread synchronisation.
# greedy takes seconds; the two DiCE methods are hours.
# Results are written after each method, so a slow one cannot lose the rest.
python run_e4.py --methods greedy dice_genetic dice_gradient --threads 1 --tag tier0
```

`simulate_tier0.py` refuses to write a dataset unless the motif carries at
least 8 bits of information and a plain PWM scan reaches AUROC ≥ 0.9 on it.
Both gates `raise SystemExit` on failure, so if the simulation step succeeds
the data is known to be learnable.

### Seeds

| Thing | Seed | Where it is set |
|---|---|---|
| Tier 0 dataset (main) | 0 | `simulate_tier0.py --seed 0` |
| Tier 0 dataset (second model) | 1 | `simulate_tier0.py --seed 1` |
| Model weights + split (main) | 0 | `train.py --seed 0` |
| Model weights + split (second) | 1 | `train.py --seed 1` |
| E1 / E2 / E3 / E4 sampling | 0 | `--seed 0`, the default in each script |

Everything is seeded through `np.random.default_rng(seed)` and
`torch.manual_seed(seed)`. The pipeline is deterministic on CPU: re-running
`simulate_tier0.py --seed 0` and `train.py --seed 0` from scratch reproduces
test AUROC 0.9314 and AUPRC 0.9325 exactly, and re-running `run_e2.py`
reproduces its table to three decimals.

Two separate seeds are used on purpose. Transferability in E3 is measured
against a model trained on **independently simulated data** (`seed 1`), not a
second model on the same data, so a counterfactual that transfers has fooled a
network that never saw the first network's training sequences.

---

## Results

Run `run_e1.py` through `run_e4.py` and you should get these. Tolerances are
tight because the pipeline is deterministic; the only variation across machines
should be in the last decimal of the timing columns.

**E1 — the model**

| | Value |
|---|---|
| Test AUROC / AUPRC (seed 0) | 0.9314 / 0.9325 |
| Test AUROC / AUPRC (seed 1) | 0.9294 / 0.9426 |
| Brier score | 0.0993 |
| Expected calibration error | 0.0209 |
| Filters matching GATA1 at r ≥ 0.75 / 0.9 / 0.99 | 23 / 15 / 9 of 64 |
| Best filter match | r = 0.999 |

Layer 1 recovers the planted motif cleanly: the top filters spell `TGATAAG`
with flat (~0 bit) flanks. All 23 matches are on the **+ strand and none on
the −**, because the simulation only ever plants the forward strand — a Tier 0
artifact worth naming rather than hiding.

**E2 — attribution (200 bound test sequences)**

| | ISM | DeepLIFT | random |
|---|---|---|---|
| Motif AUPRC | 0.517 | **0.678** | 0.138 |
| Deletion AUC (lower better) | 0.201 | **0.192** | 0.562 |
| Seconds per sequence | 0.003 | 0.010 | — |

Spearman between the two methods: median 0.767 (IQR 0.711–0.807). Reference
sensitivity (shuffled vs uniform DeepLIFT baseline): median 0.930, and the
motif AUPRC is 0.678 either way — on this task the reference choice barely
matters, which is worth stating because it usually does.

**E3 — counterfactuals (30 queries × 4 each)**

| Metric | DiCE gradient | DiCE genetic | Greedy |
|---|---|---|---|
| % valid | 100 | 100 | 100 |
| Sparsity (median edits) | 8 | 25 | **2** |
| Window rewritten | 20% | 61% | 5% |
| Diversity (mean pairwise Hamming) | 12.0 | **25.7** | 2.8 |
| **Motif creation rate** | **65%** | 32% | 6% |
| Transferability | 97% | 88% | 82% |
| Seconds per query | 88.16 | 4.12 | 0.06 |

**E4 — do the edits land where the attributions point? (top-5)**

Two definitions matter here and both follow the handout rather than the
obvious reading.

- **precision@k** is normalised by `min(|edits|, k)`, not by `k`. Dividing by
  `k` caps a 2-edit counterfactual at `2/k` however well placed its edits are,
  which penalises a method purely for being sparse.
- **Necessity** and **sufficiency** re-run the counterfactual search under a
  constraint; they do not edit an existing counterfactual. Necessity lets
  *only* the top-k positions change and reports the fraction of queries that
  still yield a valid counterfactual. Sufficiency freezes the top-k positions,
  lets the rest of the window move, and reports the fraction of
  counterfactuals the freeze destroys.

| Method | Attribution | prec@5 | rec@5 | Necessity@5 | Necessity@10 | Sufficiency |
|---|---|---|---|---|---|---|
| dice_gradient | ISM | 0.441 | 0.281 | 93% | not run | 0% |
| | *random* | *0.180* | *0.113* | | | |
| dice_genetic | ISM | 0.623 | 0.126 | 93% | not run | 0% |
| | *random* | *0.578* | *0.117* | | | |
| greedy | ISM | **0.717** | **0.717** | **90%** | **97%** | **0%** |
| | *random* | *0.099* | *0.099* | *30%* | *73%* | *0%* |

**Read the random control before the headline number.** `dice_genetic` edits a
median 25 of 41 window positions, so chance alone predicts precision ≈ 25/41 =
0.61; it scores 0.62, and at top-10 it scores 0.595 against a control of
0.595. There is no signal in that number at all. Greedy is the opposite: 0.717
against a control of 0.099, the strongest signal in the project, from the
method that creates the real motif least often.

Necessity and sufficiency are complete for greedy (6/6 configurations) and
partial for the DiCE methods (3 of 12), because each constrained search
re-runs the whole counterfactual optimisation. Run `run_e4.py --methods
dice_genetic dice_gradient --threads 1` to complete the grid; budget several
hours per method.

Sufficiency is **0% in every setting**. Freezing the top positions never
prevents a flip, because the remaining 31 to 36 window positions can always
produce one. That is a property of the task, not a bug, and it matches the
handout's warning and the Vlontzou et al. result.

---

## Files

**Written for this project**

| File | What it does |
|---|---|
| `motif.py` | GATA1 PFM, information content, PWM log-odds, scanning. The 8-bit gate. |
| `simulate_tier0.py` | Generates Tier 0. Enforces the IC and PWM-ceiling gates before writing. |
| `model.py` | `DeepBindCNN`, 34,753 parameters. Returns **logits**, not probabilities. |
| `train.py` | Training loop, best-on-validation checkpointing, writes `*_metrics.json`. |
| `dinuc.py` | Altschul–Erikson dinucleotide-preserving shuffle. Self-tests with `python dinuc.py`. |
| `attribution.py` | `ism()` and `deeplift()`. Both return a (4, L) matrix and an (L,) per-position score. |
| `motif_scan.py` | FIMO scanning via `memelite`; `motif_creation()`. Self-tests with `python motif_scan.py`. |
| `greedy.py` | Greedy directed-evolution counterfactual baseline. |
| `dice_setup.py` | Everything needed to make DiCE work on DNA (handout Section 6). |
| `run_e1.py` | E1: calibration curve, Brier, ECE, first-layer filter logos vs GATA1. |
| `run_e2.py` | E2: ISM vs DeepLIFT — motif AUPRC, agreement, deletion curves, reference check. |
| `run_e3.py` | E3: the three counterfactual methods and the Section 7.2 table. |
| `run_e4.py` | E4: edit/attribution overlap, necessity and sufficiency. |

**Supplied with the handout, unmodified**

`tier1_loader.py`, `build_tier1.py`, `tier1_CTCF_K562.{npz,meme,json}`,
`requirements.txt`, `COMP565_Fall2026_Course_Project_RegExplain.pdf`.

The Tier 1 dataset is 40,000 real CTCF ChIP-seq windows (ENCODE `ENCFF042WXA`,
GRCh38) with dinucleotide-shuffled negatives and **chromosome-held-out splits
that must not be re-split** — chr1/chr2 test, chr8/chr9 validation, rest train.
Per handout Section 10 the `.npz` is referenced by name, not committed. Load it
with `tier1_loader.load_tier1`, never by opening the `.npz` directly.

---

## Three things that will cost you time if you skip them

1. **`model.py` uses three separate `nn.ReLU()` modules, not one reused three
   times.** Captum hooks each non-linear layer to compute DeepLIFT. A module
   called at three depths gets three sets of hooks it cannot tell apart and the
   attributions come out silently wrong — no error, no warning, just bad
   numbers. ReLU has no parameters, so this costs nothing and checkpoints still
   load either way.

2. **DiCE position columns are zero-padded (`p000`…`p100`).** DiCE groups
   one-hot columns by name prefix, so `p1` would also capture `p10_A`…`p19_T`
   and `p100_*`: groups of 48 columns instead of 4, a sum-to-one penalty of
   27,806 against a hinge loss of 3.7, and an empty `features_to_vary` so every
   gradient is zero for 5,000 iterations. The error message blames the weights.
   See the docstring in `dice_setup.py`.

3. **`fimo(...)` must be called with `dim=0`.** With `dim=1` it silently drops
   sequences that have no hit, which destroys the index mapping between
   originals and counterfactuals and quietly corrupts the motif-creation rate.

---

## What is not in this repository

`data/`, `checkpoints/`, `results/` and `figures/` are gitignored. They are all
regenerated by the commands above, and the figures are embedded directly in the
LaTeX report rather than tracked here.
