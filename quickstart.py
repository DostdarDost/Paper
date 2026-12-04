"""Quick start: fit RGR-RB on one train/test split and print accuracy and interpretable quantities.

    python examples/quickstart.py --dataset D2
"""
import argparse
import os
import sys

import warnings

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rgrrb import NAMES, RGRRB, Design, load  # noqa: E402


def tree_features(d, fit_rows, rows):
    """Raw numeric columns plus pandas categories whose levels are learned on `fit_rows`."""
    import pandas as pd
    T = d["tree_num"].iloc[rows].reset_index(drop=True).copy()
    for c in d["cat"].columns:
        vc = d["cat"][c].iloc[fit_rows].value_counts()
        lev = list(vc[vc >= 3].index[:500])
        s = d["cat"][c].iloc[rows].where(d["cat"][c].iloc[rows].isin(lev), "__other__")
        T[c] = pd.Categorical(s.values, categories=lev + ["__other__"])
    return T


warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="D2", choices=["D1", "D2", "D3"])
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    d = load(args.dataset, args.data_dir)
    y = np.log(d["price"])
    n = len(y)
    tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=42)
    tr_in, va_in = train_test_split(np.arange(len(tr)), test_size=0.1, random_state=42)

    des = Design().fit(d["num_lin"].iloc[tr], d["cat"].iloc[tr])
    X = des.transform(d["num_lin"], d["cat"])
    T = tree_features(d, tr, np.concatenate([tr, te]))
    Ttr, Tte = T.iloc[: len(tr)].reset_index(drop=True), T.iloc[len(tr):].reset_index(drop=True)

    model = RGRRB().fit(X[tr], Ttr, y[tr], des.groups, tr_in, va_in)
    pred = np.exp(model.predict(X[te], Tte))
    yt = d["price"][te]
    r2 = 1 - np.sum((yt - pred) ** 2) / np.sum((yt - yt.mean()) ** 2)
    rmse_log = np.sqrt(np.mean((np.log(yt) - np.log(pred)) ** 2))
    print(f"{NAMES[args.dataset]}: n = {n:,}, test listings = {len(te):,}")
    print(f"  R^2 (price) = {r2:.3f}   RMSE (log price) = {rmse_log:.4f}")
    print(f"  selected delta = {model.delta_}, stage-2 loss = {model.loss_}, eta* = {model.eta_:.3f}")

    # interpretable linear part (coefficients on the original scale)
    cn = des.colnames
    b = model.lin.coef_[1:]
    b_age, b_age2 = b[cn.index("age")] / des.sd["age"], b[cn.index("age2")] / des.sd["age2"]
    ages = d["num_lin"]["age"].values
    dep = 100 * (1 - np.exp(np.mean(b_age + 2 * b_age2 * ages)))
    print(f"  implied annual depreciation = {dep:.1f}%")
    print(f"  mileage elasticity = {b[cn.index('log_km')] / des.sd['log_km']:.3f}")


if __name__ == "__main__":
    main()
