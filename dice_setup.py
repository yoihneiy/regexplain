"""Making DiCE work on DNA (handout Section 6).

Every line here exists because something broke without it in the reference
run. Read Section 6 alongside this file.

The idea: treat a 101 bp sequence as 101 categorical features, each with
levels A, C, G, T. DiCE one-hot encodes them (404 columns). For the gradient
method it relaxes them to values in [0,1], with a penalty forcing the four
levels at each position to sum to one, then takes the arg max at the end.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import dice_ml
from dice_ml.utils.helpers import DataTransfomer

from attribution import predict
from tier1_loader import onehot

BASES = "ACGT"
OUTCOME = "bound"


def position_columns(length=101):
    """Column names p000 ... p100.

    The zero padding matters. DiCE groups the one-hot columns of one feature
    by matching the start of the name. Named p0 ... p100, the feature "p1"
    also grabs p10_A ... p19_T and p100_A ... p100_T. In the reference run
    that gave groups of 48 columns instead of 4, so the sum-to-one penalty
    charged (12-1)^2 per group: a loss of 27,806 against a hinge loss of 3.7.
    It also made features_to_vary empty, so every gradient was zero and
    nothing moved for 5,000 iterations. The error message blamed the weights.
    """
    return [f"p{i:03d}" for i in range(length)]


def seqs_to_frame(seqs, labels=None, cols=None):
    """(n, L) ints -> DataFrame of single letters."""
    cols = cols or position_columns(seqs.shape[1])

    # SUBOPTIMAL: builds 202,000 one-character Python strings.
    # np.array(list(BASES))[seqs] would do the lookup in one step. Runs once.
    df = pd.DataFrame([[BASES[b] for b in row] for row in seqs], columns=cols)
    if labels is not None:
        df[OUTCOME] = np.asarray(labels).astype(int)
    return df


def build_data(seqs, labels):
    """The dice_ml.Data object describing the feature space."""
    cols = position_columns(seqs.shape[1])
    df = seqs_to_frame(seqs, labels, cols)
    data = dice_ml.Data(dataframe=df, continuous_features=[],
                        outcome_name=OUTCOME)
    return data, df, cols


def encoded_column_order(data, df):
    """The 404 one-hot column names, in DiCE's order.

    Read it off the transformer. DiCE picks the order itself and it is not
    the obvious one.
    """
    t = DataTransfomer("ohe-min-max")
    t.feed_data_params(data)
    t.initialize_transform_func()
    return [c for c in t.transform(df.iloc[[0]]).columns if c != OUTCOME]


class FlatWrapper(nn.Module):
    """Lets the CNN read the flat 404-column frame DiCE hands it.

    The gradient method passes the transformed frame, not an (N, 4, 101)
    tensor, so this puts the columns back in channel order.
    """

    def __init__(self, cnn, enc, length=101):
        super().__init__()
        self.cnn = cnn
        self.length = length

        idx = {}
        for j, c in enumerate(enc):                 # "p053_G" -> (53, 2)
            pos, base = c.rsplit("_", 1)
            idx[(int(pos[1:]), BASES.index(base))] = j

        # SUBOPTIMAL: a dict plus a nested comprehension. One argsort over
        # parsed keys would do it. Runs once, so clarity wins.
        perm = np.array([[idx[(p, b)] for p in range(length)] for b in range(4)])
        self.register_buffer("perm", torch.tensor(perm.ravel()))

    def forward(self, x):
        x = x.float()
        # DiCE passes a flat vector in some code paths and a batch in others.
        # Without this branch you get a shape error from deep inside DiCE.
        squeeze = (x.dim() == 1)
        if squeeze:
            x = x.unsqueeze(0)
        z = x[:, self.perm].reshape(-1, 4, self.length)
        out = torch.sigmoid(self.cnn(z)).reshape(-1, 1)
        return out[0] if squeeze else out


def gradient_model(net, data, df, length=101):
    """dice_ml.Model for the gradient method.

    func="ohe-min-max" is required. With func=None the transformer does
    nothing, DiCE sends 101 raw columns instead of 404, and you get
    "IndexError: index 104 is out of bounds" from inside forward().
    """
    enc = encoded_column_order(data, df)
    wrapper = FlatWrapper(net, enc, length)
    return dice_ml.Model(model=wrapper, backend="PYT", func="ohe-min-max")


class SklearnWrapper:
    """Plain predict_proba object for the genetic method.

    The genetic search only queries the model, so nothing needs gradients and
    there is no relaxation. It passes the raw letter frame, so this turns
    letters back into indices.
    """

    def __init__(self, net, length=101):
        self.net = net
        self.length = length
        self._lookup = {c: i for i, c in enumerate(BASES)}

    def _to_int(self, X):
        if isinstance(X, pd.DataFrame):
            X = X.values
        X = np.asarray(X)
        if X.ndim == 1:
            X = X[None, :]
        if X.dtype.kind in "iuf":            # already numeric
            return X.astype(np.int8)
        # SUBOPTIMAL: Python loop over every cell. np.searchsorted would
        # vectorise it. The forward passes dominate anyway.
        return np.array([[self._lookup[c] for c in row] for row in X],
                        dtype=np.int8)

    def predict_proba(self, X):
        p = predict(self.net, onehot(self._to_int(X)))
        return np.stack([1.0 - p, p], axis=1)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def genetic_model(net, length=101):
    return dice_ml.Model(model=SklearnWrapper(net, length), backend="sklearn")


def editable_columns(start=30, stop=71):
    """The middle 41 bp, where a motif in a centred window will be.

    Report that you did this. It caps sparsity, bounds the search cost, and
    keeps the three methods comparable.
    """
    return [f"p{i:03d}" for i in range(start, stop)]
