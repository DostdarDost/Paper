# %% [markdown]
# # RGR-RB: Robust Generalized Ridge with Residual Boosting for Used-Car Price Prediction
#
# Companion notebook for the revised manuscript (Zafar, Rehman, Ali, Choi).
#
# This notebook addresses every reviewer comment of Prof. Choi:
#
# | # | Comment | Where it is addressed |
# |---|---------|-----------------------|
# | 1 | OLS/Ridge derivations are textbook | Derivations moved to a short background; the new estimator (RGR-RB) is the core (Sec. 3) |
# | 2 | No new estimator / framework | **RGR-RB**: Huber-weighted, group-penalised generalized ridge backbone + early-stopped residual boosting |
# | 3 | No theory (error bounds, stability) | Sec. 4: closed form & uniqueness, exact MSE, Hoerl–Kennard-type improvement bound, condition-number and perturbation bounds, LOO identity, IRLS monotone descent — all verified numerically |
# | 4 | No innovation in selection/interpretability/optimisation | Closed-form weighted GCV for group penalties (selection), additive linear-plus-correction decomposition (interpretability), MM/IRLS solver (optimisation) |
# | 5 | Data too small | Three datasets: 301, 15,411 and ~300k listings (two countries) |
# | 6 | 17 IQR removals without comparison | Sec. 6: three outlier protocols compared for every model |
# | 7 | Insufficient benchmarks | 15 models incl. Lasso, Elastic Net, Huber, KNN, RF, XGBoost, LightGBM, MLP; Friedman test + Wilcoxon tests |
#
# **Disconnects:** results are saved to Google Drive (`MyDrive/RGR_RB`) after every fold. If Colab disconnects, reconnect and
# press *Run all* again: finished folds are loaded from `checkpoints/` and the run continues where it stopped.
#
# **Runtime:** about 50–60 min on a 2-core CPU. On a Colab GPU runtime (Runtime → Change runtime type → T4 GPU) XGBoost runs on the GPU automatically; the other models are CPU-bound, so expect roughly 40–50 min. Set `QUICK=1` (env var) or edit `QUICK = True` for a ~8 min smoke test.
#
# Outputs: all figures in `outputs/figures/`, all tables (CSV/JSON) in `outputs/tables/`.

# %%
# Colab already ships lightgbm and xgboost; uncomment if needed.
# !pip -q install lightgbm xgboost

import os, time, json, math, warnings, urllib.request, pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import linalg, stats
import matplotlib
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, RepeatedKFold, train_test_split
from sklearn.linear_model import Ridge, Lasso, ElasticNet, HuberRegressor, LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")
QUICK = bool(int(os.environ.get("QUICK", "0")))   # set True for a fast smoke test

# ---- GPU detection (Colab: Runtime > Change runtime type > T4 GPU) ----
import shutil, subprocess
def _has_cuda():
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).returncode == 0
    except Exception:
        return False
USE_GPU = _has_cuda() and not bool(int(os.environ.get("FORCE_CPU", "0")))
XGB_DEVICE = "cuda" if USE_GPU else "cpu"
print("GPU available:", USE_GPU, "| XGBoost device:", XGB_DEVICE)
if USE_GPU:
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
SEED = 42
# ---- Save everything to Google Drive so a Colab disconnect does not lose finished work ----
USE_DRIVE = True          # set False to keep outputs only on the temporary Colab disk
try:
    from google.colab import drive
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if IN_COLAB and USE_DRIVE:
    drive.mount("/content/drive")
    BASE = "/content/drive/MyDrive/RGR_RB"
    OUT, DATA_DIR = f"{BASE}/outputs", f"{BASE}/data"
else:
    OUT, DATA_DIR = os.environ.get("OUT", "outputs"), os.environ.get("DATA", "data")
FIG, TAB, DATA = f"{OUT}/figures", f"{OUT}/tables", DATA_DIR
CKPT = f"{OUT}/checkpoints"     # finished folds are stored here; re-running skips them
os.makedirs(CKPT, exist_ok=True)
print("outputs ->", OUT)
for d in (FIG, TAB, DATA):
    os.makedirs(d, exist_ok=True)
rng_global = np.random.default_rng(SEED)

# Plot style: thin marks, recessive grid, fixed categorical order
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": "#c3c2b7", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "axes.prop_cycle": matplotlib.cycler(color=PAL), "legend.frameon": False,
})

def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight")
    plt.show() if not os.environ.get("NOSHOW") else None
    plt.close(fig)

print("QUICK mode:", QUICK)

# %% [markdown]
# ## 1. Data acquisition
# All three datasets are public (Kaggle mirrors on GitHub), so the notebook is fully reproducible.
#
# * **D1 – CarDekho-301** (India): the dataset of the original manuscript.
# * **D2 – CarDekho-15k** (India): 15,411 listings with engine/power/mileage specs.
# * **D3 – Craigslist-US** (USA): 426,880 raw listings scraped from Craigslist (Kaggle, A. Reese).

# %%
URLS = {
    "D1": ("cardekho301.csv", "https://raw.githubusercontent.com/krishnaik06/Car-Price-Prediction/master/car%20data.csv"),
    "D2": ("cardekho15k.csv", "https://raw.githubusercontent.com/manishkr1754/CarDekho_Used_Car_Price_Prediction/main/notebooks/data/cardekho_dataset.csv"),
    "D3": ("craigslist_vehicles.csv", "https://media.githubusercontent.com/media/jbeno/usedcar/main/data/vehicles.csv"),
}
def fetch(key):
    fname, url = URLS[key]
    path = os.path.join(DATA, fname)
    if not os.path.exists(path):
        print("downloading", key, "...")
        urllib.request.urlretrieve(url, path)
    return pd.read_csv(path)

raw = {k: fetch(k) for k in URLS}
for k, v in raw.items():
    print(k, v.shape)

# %% [markdown]
# ## 2. Preprocessing
# *Validity filtering* removes impossible records only (e.g. price = 0, 3.7 billion USD, odometer > 500k,
# exact duplicates). This is **not** statistical outlier removal – heavy tails stay in the data and are handled by
# the robust estimator (Sec. 6 compares outlier-removal protocols explicitly).
#
# For each dataset we keep three views:
# * `num_lin` – depreciation-aware numeric basis for linear models (age, age², log-km, log-specs),
# * `cat` – categorical variables (rare levels pooled to `other` inside each training fold),
# * `tree` – raw numerics + pandas categories for tree models,
# * `paper` – the raw-price, raw-feature setting of the original manuscript (for MLR/Ridge "paper" baselines).

# %%
def prep_D1(df):
    df = df.copy()
    ref_year = df["Year"].max() + 1
    age = (ref_year - df["Year"]).astype(float)
    km = df["Kms_Driven"].astype(float)
    pp = df["Present_Price"].astype(float)
    price = df["Selling_Price"].astype(float)  # lakh INR
    num_lin = pd.DataFrame({"age": age, "age2": age**2, "log_km": np.log1p(km),
                            "log_present_price": np.log(pp), "owner": df["Owner"].astype(float)})
    cat = pd.DataFrame({"car_name": df["Car_Name"].str.lower().str.strip(), "fuel": df["Fuel_Type"],
                        "seller": df["Seller_Type"], "transmission": df["Transmission"]})
    tree = pd.DataFrame({"age": age, "km": km, "present_price": pp, "owner": df["Owner"].astype(float)})
    paper_num = pd.DataFrame({"age": age, "km": km, "present_price": pp, "owner": df["Owner"].astype(float)})
    paper_cat = cat[["fuel", "seller", "transmission"]]
    return dict(price=price.values, num_lin=num_lin, cat=cat, tree_num=tree, paper_num=paper_num,
                paper_cat=paper_cat, age_col="age", km_col="log_km", unit="lakh INR")

def prep_D2(df):
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")]).copy()
    df = df[(df.selling_price > 0) & (df.km_driven > 0) & (df.km_driven <= 1_000_000)]
    df = df[(df.engine > 0) & (df.max_power > 0) & (df.mileage > 0)].drop_duplicates()
    age = df["vehicle_age"].astype(float)
    km = df["km_driven"].astype(float)
    price = df["selling_price"].astype(float) / 1e5     # lakh INR (same unit as D1)
    num_lin = pd.DataFrame({"age": age, "age2": age**2, "log_km": np.log1p(km),
                            "log_engine": np.log(df.engine), "log_power": np.log(df.max_power),
                            "mileage": df.mileage.astype(float), "seats": df.seats.astype(float)})
    cat = pd.DataFrame({"brand": df.brand.str.lower(), "model": (df.brand + " " + df.model).str.lower(),
                        "seller": df.seller_type, "fuel": df.fuel_type, "transmission": df.transmission_type})
    tree = pd.DataFrame({"age": age, "km": km, "engine": df.engine.astype(float),
                         "power": df.max_power.astype(float), "mileage": df.mileage.astype(float),
                         "seats": df.seats.astype(float)})
    paper_num = tree.copy()
    paper_cat = cat[["seller", "fuel", "transmission"]]
    out = dict(price=price.values, num_lin=num_lin, cat=cat, tree_num=tree, paper_num=paper_num,
               paper_cat=paper_cat, age_col="age", km_col="log_km", unit="lakh INR")
    return {k: (v.reset_index(drop=True) if isinstance(v, pd.DataFrame) else v) for k, v in out.items()}

def prep_D3(df):
    df = df.copy()
    df = df[(df.price >= 500) & (df.price <= 150_000)]
    df = df[(df.year >= 1990) & (df.year <= 2021)]
    df = df[(df.odometer > 0) & (df.odometer <= 500_000)]
    df = df.dropna(subset=["manufacturer", "model", "fuel", "transmission"])
    feat = ["price", "year", "manufacturer", "model", "condition", "cylinders", "fuel", "odometer",
            "title_status", "transmission", "drive", "size", "type", "paint_color", "state"]
    df = df[feat].drop_duplicates()
    age = (2022 - df["year"]).astype(float)
    km = df["odometer"].astype(float) * 1.609344   # miles -> km for uniform reporting
    price = df["price"].astype(float) / 1000.0     # thousand USD
    model1 = df["model"].astype(str).str.lower().str.strip().str.split().str[:1].str.join(" ")
    num_lin = pd.DataFrame({"age": age, "age2": age**2, "log_km": np.log1p(km)})
    cats = ["manufacturer", "condition", "cylinders", "fuel", "title_status", "transmission",
            "drive", "size", "type", "paint_color", "state"]
    cat = df[cats].fillna("missing").astype(str)
    cat.insert(1, "model", df["manufacturer"].astype(str) + " " + model1)
    tree = pd.DataFrame({"age": age, "km": km})
    paper_num = tree.copy()
    paper_cat = cat[["fuel", "transmission", "condition", "title_status"]]
    out = dict(price=price.values, num_lin=num_lin, cat=cat, tree_num=tree, paper_num=paper_num,
               paper_cat=paper_cat, age_col="age", km_col="log_km", unit="thousand USD")
    return {k: (v.reset_index(drop=True) if isinstance(v, pd.DataFrame) else v) for k, v in out.items()}

DS = {"D1": prep_D1(raw["D1"]), "D2": prep_D2(raw["D2"]), "D3": prep_D3(raw["D3"])}
NAMES = {"D1": "CarDekho-301", "D2": "CarDekho-15k", "D3": "Craigslist-US"}
if QUICK:   # subsample the large set for a smoke test
    idx = np.random.default_rng(0).choice(len(DS["D3"]["price"]), 20000, replace=False)
    DS["D3"] = {k: (v.iloc[idx].reset_index(drop=True) if isinstance(v, pd.DataFrame) else
                    (v[idx] if isinstance(v, np.ndarray) else v)) for k, v in DS["D3"].items()}
del raw
summary = []
for k, d in DS.items():
    p = d["price"]
    summary.append(dict(dataset=k, name=NAMES[k], n=len(p), n_num=d["num_lin"].shape[1], n_cat=d["cat"].shape[1],
                        cat_levels=int(sum(d["cat"][c].nunique() for c in d["cat"])), unit=d["unit"],
                        mean=p.mean(), median=np.median(p), skew=stats.skew(p), kurt=stats.kurtosis(p)))
summary = pd.DataFrame(summary)
summary.to_csv(f"{TAB}/dataset_summary.csv", index=False)
summary

# %% [markdown]
# ### EDA: price distributions (raw vs log)
# Raw prices are strongly right-skewed and heavy-tailed in all three markets; the log transform makes the
# distribution nearly symmetric, which motivates the log-price model of Sec. 3.

# %%
fig, axes = plt.subplots(2, 3, figsize=(10, 5))
for j, (k, d) in enumerate(DS.items()):
    p = d["price"]
    axes[0, j].hist(p, bins=60, color=PAL[0], edgecolor="white", linewidth=0.3)
    axes[0, j].set_title(f"{NAMES[k]} (n={len(p):,})")
    axes[0, j].set_xlabel(f"price ({d['unit']})")
    axes[1, j].hist(np.log(p), bins=60, color=PAL[2], edgecolor="white", linewidth=0.3)
    axes[1, j].set_xlabel("log price")
    axes[0, j].text(0.97, 0.9, f"skew={stats.skew(p):.2f}\nkurt={stats.kurtosis(p):.1f}", ha="right", va="top",
                    transform=axes[0, j].transAxes, color=INK2, fontsize=8)
    axes[1, j].text(0.97, 0.9, f"skew={stats.skew(np.log(p)):.2f}", ha="right", va="top",
                    transform=axes[1, j].transAxes, color=INK2, fontsize=8)
axes[0, 0].set_ylabel("count"); axes[1, 0].set_ylabel("count")
savefig(fig, "fig_price_distributions")

fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for j, (k, d) in enumerate(DS.items()):
    age, lp = d["num_lin"]["age"].values, np.log(d["price"])
    g = pd.DataFrame({"age": age, "lp": lp}).groupby("age")["lp"].agg(["median", lambda s: s.quantile(.25),
                                                                       lambda s: s.quantile(.75), "size"])
    g = g[g["size"] >= 10]
    axes[j].fill_between(g.index, g.iloc[:, 1], g.iloc[:, 2], color=PAL[0], alpha=0.18, linewidth=0)
    axes[j].plot(g.index, g["median"], color=PAL[0])
    axes[j].set_title(NAMES[k]); axes[j].set_xlabel("vehicle age (years)")
axes[0].set_ylabel("log price (median, IQR band)")
savefig(fig, "fig_depreciation_eda")

# %% [markdown]
# ## 3. The proposed estimator: RGR-RB
#
# **Stage 1 – Robust Generalized Ridge (RGR).** With log price $y_i$ and design row $x_i$ (intercept, numeric basis,
# one-hot categories) we solve
# $$\min_\beta\ J(\beta)=\sum_i \rho_c(y_i-x_i^\top\beta)+\tfrac12\beta^\top\Lambda\beta,\qquad
# \Lambda=\mathrm{diag}(0,\lambda_{num}I,\lambda_{cat}I),$$
# where $\rho_c$ is the Huber loss with $c=1.345\,\hat s$ ($\hat s$ = MAD scale). The solution is computed by
# IRLS: $\beta^{(t+1)}=(X^\top W^{(t)}X+\Lambda)^{-1}X^\top W^{(t)}y$, $w_i=\min(1,c/|r_i|)$ – a
# majorize–minimize scheme with monotone descent (Theorem 5). The two group penalties are selected in closed
# form by weighted GCV, $\mathrm{GCV}=n\sum_i w_ir_i^2/(n-\mathrm{tr}\,H)^2$, $\mathrm{tr}\,H=\mathrm{tr}[(X^\top WX+\Lambda)^{-1}X^\top WX]$.
#
# The robustness level $\delta\in\{1.345,2,3,\infty\}$ is chosen on a validation split ($\delta=\infty$ recovers the
# non-robust group ridge when the data are clean).
#
# **Stage 2 – Residual Boosting (RB).** A gradient-boosted tree ensemble $\hat g$ (loss: $\ell_2$ or Huber with the
# Stage-1 threshold, chosen on validation) is fitted to Stage-1 residuals and early-stopped. It is blended with the
# closed-form optimal weight $\eta^*=\Pi_{[0,1]}(\langle r,\hat g\rangle/\|\hat g\|^2)$ on the validation split, so the hybrid is
# never worse on validation than either Stage 1 alone ($\eta=0$) or the plain sum ($\eta=1$) (Proposition 6).
# Prediction: $\hat y(x)=x^\top\hat\beta+\eta^*\hat g(x)$, so the global, auditable depreciation coefficients remain explicit.

# %%
class Design:
    """Fold-safe design matrix: standardized numeric basis + one-hot categories (rare levels -> 'other')."""
    def __init__(self, max_levels=300, min_count=3):
        self.max_levels, self.min_count = max_levels, min_count
    def fit(self, num, cat):
        self.mu, self.sd = num.mean(), num.std().replace(0, 1.0)
        self.levels = {}
        for c in cat.columns:
            vc = cat[c].value_counts()
            vc = vc[vc >= self.min_count].iloc[: self.max_levels]
            self.levels[c] = list(vc.index)
        self.groups = np.array([0] * num.shape[1] + [1] * sum(len(v) + 1 for v in self.levels.values()))
        self.colnames = list(num.columns) + [f"{c}={l}" for c, v in self.levels.items() for l in v + ["other"]]
        return self
    def transform(self, num, cat):
        Z = ((num - self.mu) / self.sd).values.astype(np.float64)
        blocks, n = [sp.csr_matrix(Z)], len(num)
        for c, lev in self.levels.items():
            m = {l: i for i, l in enumerate(lev)}
            idx = cat[c].map(m).fillna(len(lev)).astype(int).values
            blocks.append(sp.csr_matrix((np.ones(n), (np.arange(n), idx)), shape=(n, len(lev) + 1)))
        return sp.hstack(blocks, format="csr")

def huber_loss(r, c):
    a = np.abs(r)
    return np.where(a <= c, 0.5 * r**2, c * a - 0.5 * c**2)

class RGR:
    """Robust (Huber) generalized ridge with group penalties chosen by weighted GCV and IRLS/MM solver."""
    def __init__(self, groups=True, huber=True, delta=1.345, grid=None, max_iter=100, tol=1e-8):
        self.groups_on, self.huber, self.delta = groups, huber, delta
        self.grid = np.logspace(-7, -0.5, 14) if grid is None else grid
        self.max_iter, self.tol = max_iter, tol
    @staticmethod
    def _gram(X1, w, y):
        Xw = X1.multiply(w[:, None]).tocsr()
        G = (X1.T @ Xw).toarray()
        b = np.asarray(Xw.T @ y).ravel()
        return G, b
    def _lam_vec(self, ln, lc):
        return np.concatenate([[0.0], np.where(self.g == 0, ln, lc)])
    def _solve(self, G, b, lam):
        A = G + np.diag(lam)
        try:
            cf = linalg.cho_factor(A, check_finite=False)
            return linalg.cho_solve(cf, b, check_finite=False), cf
        except linalg.LinAlgError:
            A = A + 1e-10 * np.eye(len(A))
            cf = linalg.cho_factor(A, check_finite=False)
            return linalg.cho_solve(cf, b, check_finite=False), cf
    def _select(self, X1, y, w, G, b):
        n, best = len(y), (np.inf, None)
        pairs = [(a, c) for a in self.grid for c in self.grid] if self.groups_on else [(a, a) for a in self.grid]
        for a, c in pairs:
            lam = self._lam_vec(n * a, n * c)
            beta, cf = self._solve(G, b, lam)
            r = y - X1 @ beta
            df = np.trace(linalg.cho_solve(cf, G, check_finite=False))
            gcv = n * np.sum(w * r**2) / max(n - df, 1.0) ** 2
            if gcv < best[0]:
                best = (gcv, lam, df)
        self.gcv_, self.df_ = best[0], best[2]
        return best[1]
    def _irls(self, X1, y, lam, beta):
        hist = []
        for it in range(self.max_iter):
            r = y - X1 @ beta
            hist.append(huber_loss(r, self.c_).sum() + 0.5 * np.sum(lam * beta**2))
            w = np.minimum(1.0, self.c_ / np.maximum(np.abs(r), 1e-12))
            G, b = self._gram(X1, w, y)
            beta_new, _ = self._solve(G, b, lam)
            if np.linalg.norm(beta_new - beta) <= self.tol * (1 + np.linalg.norm(beta)):
                beta = beta_new
                break
            beta = beta_new
        r = y - X1 @ beta
        hist.append(huber_loss(r, self.c_).sum() + 0.5 * np.sum(lam * beta**2))
        w = np.minimum(1.0, self.c_ / np.maximum(np.abs(r), 1e-12))
        return beta, w, hist
    def fit(self, X, y, groups):
        self.g = groups
        X1 = sp.hstack([sp.csr_matrix(np.ones((X.shape[0], 1))), X], format="csr")
        w = np.ones(len(y))
        G, b = self._gram(X1, w, y)
        lam = self._select(X1, y, w, G, b)
        beta, _ = self._solve(G, b, lam)
        self.hist_ = []
        self.c_ = None
        if self.huber:
            r = y - X1 @ beta
            self.s_ = 1.4826 * np.median(np.abs(r - np.median(r)))
            self.c_ = self.delta * self.s_
            beta, w, h1 = self._irls(X1, y, lam, beta)            # IRLS with GCV-selected penalties
            G, b = self._gram(X1, w, y)
            lam = self._select(X1, y, w, G, b)                    # re-select penalties under robust weights
            beta, w, h2 = self._irls(X1, y, lam, beta)
            self.hist_ = [h1, h2]
        self.lam_, self.coef_, self.w_ = lam, beta, w
        return self
    def predict(self, X):
        return self.coef_[0] + X @ self.coef_[1:]

def lgb_params(n, objective="regression", alpha=None):
    nl, mcs = (7, 5) if n < 1000 else ((31, 20) if n < 50000 else (127, 50))
    p = dict(objective=objective, learning_rate=0.05, num_leaves=nl, min_child_samples=mcs,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
             n_estimators=3000, verbose=-1, random_state=SEED, n_jobs=-1)
    if alpha is not None:
        p["alpha"] = alpha
    return p

class RGRRB:
    """Stage 1: RGR with data-adaptive robustness delta; Stage 2: early-stopped residual boosting
    (loss chosen on validation) blended with the closed-form optimal weight eta* in [0, 1]."""
    DELTAS = (1.345, 2.0, 3.0, np.inf)
    def __init__(self, huber=True, groups=True):
        self.huber, self.groups = huber, groups
    def fit(self, Xl, Xt, y, groups, tr_idx, va_idx):
        ytr, yva = y[tr_idx], y[va_idx]
        # (i) robustness level delta chosen on the validation split (delta = inf -> non-robust GR)
        best = (np.inf, None)
        for dl in (self.DELTAS if self.huber else (np.inf,)):
            m = RGR(groups=self.groups, huber=np.isfinite(dl), delta=dl if np.isfinite(dl) else 1.345)
            m.fit(Xl[tr_idx], ytr, groups)
            e = np.mean((yva - m.predict(Xl[va_idx])) ** 2)
            if e < best[0]:
                best = (e, m, dl)
        self.lin, self.delta_ = best[1], best[2]
        r_tr, r_va = ytr - self.lin.predict(Xl[tr_idx]), yva - self.lin.predict(Xl[va_idx])
        # (ii) residual booster; loss (l2 / Huber with the Stage-1 threshold) chosen on validation
        losses = ["l2", "huber"] if (self.huber and np.isfinite(self.delta_)) else ["l2"]
        best = (np.inf, None, None)
        for loss in losses:
            params = lgb_params(len(tr_idx), "huber", alpha=self.lin.c_) if loss == "huber" else lgb_params(len(tr_idx))
            g = lgb.LGBMRegressor(**params)
            g.fit(Xt.iloc[tr_idx], r_tr, eval_set=[(Xt.iloc[va_idx], r_va)], eval_metric="l2",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            gv = g.predict(Xt.iloc[va_idx])
            # (iii) closed-form optimal blend eta* = clip(<r,g>/<g,g>, 0, 1)  (Proposition 6)
            eta = float(np.clip(r_va @ gv / max(gv @ gv, 1e-12), 0.0, 1.0))
            e = np.mean((r_va - eta * gv) ** 2)
            if e < best[0]:
                best = (e, g, loss, eta)
        _, self.gbm, self.loss_, self.eta_ = best
        self.use_gbm_ = self.eta_ > 0
        self.val_mse_ = (float(np.mean(r_va ** 2)), float(best[0]))
        return self
    def predict(self, Xl, Xt, part="full"):
        f = self.lin.predict(Xl)
        if part == "linear" or not self.use_gbm_:
            return f
        return f + self.eta_ * self.gbm.predict(Xt)

# %% [markdown]
# ## 4. Theory checks (numerical verification of Theorems 1–6)
# We verify each theoretical statement of the manuscript on the real design matrices:
# * **Thm 2/3** exact MSE of ridge and the Hoerl–Kennard-type region $0<\lambda<2\sigma^2/\max_j\alpha_j^2$ in which ridge beats OLS (semi-synthetic Monte Carlo on the D1 design),
# * **Thm 4** condition number $\kappa(X^\top X+\lambda I)=(d_1^2+\lambda)/(d_p^2+\lambda)$ and perturbation bound $\|\Delta\hat\beta\|\le\|\delta\|/(2\sqrt{\lambda_{\min}})$,
# * **Prop 5** exact leave-one-out identity $e_{(i)}=e_i/(1-h_{ii})$,
# * **Thm 5** monotone descent of the IRLS/MM objective.

# %%
def centered_dense(d, use_cat=True):
    des = Design().fit(d["num_lin"], d["cat"] if use_cat else d["cat"].iloc[:, :0])
    X = des.transform(d["num_lin"], d["cat"] if use_cat else d["cat"].iloc[:, :0]).toarray()
    return X - X.mean(0), des

# (a) MSE(lambda): theory vs Monte Carlo on the D1 design (numeric + low-cardinality categories)
d1 = DS["D1"]
des_small = Design().fit(d1["num_lin"], d1["cat"][["fuel", "seller", "transmission"]])
Xs = des_small.transform(d1["num_lin"], d1["cat"][["fuel", "seller", "transmission"]]).toarray()
Xs = Xs - Xs.mean(0)
U, dsv, Vt = np.linalg.svd(Xs, full_matrices=False)
keep = dsv > 1e-8 * dsv[0]
U, dsv, Vt = U[:, keep], dsv[keep], Vt[keep]
Xs = U * dsv @ Vt                                   # full-column-rank projection of the design
ylog1 = np.log(d1["price"]); ylog1 = ylog1 - ylog1.mean()
beta_star = Vt.T @ ((U.T @ ylog1) / dsv)              # OLS fit used as "truth"
sigma2 = np.sum((ylog1 - Xs @ beta_star) ** 2) / (len(ylog1) - len(dsv))
alpha = Vt @ beta_star
def mse_theory(lam):
    return sigma2 * np.sum(dsv**2 / (dsv**2 + lam) ** 2) + lam**2 * np.sum(alpha**2 / (dsv**2 + lam) ** 2)
lams = np.logspace(-3, 3.5, 60)
mse_th = np.array([mse_theory(l) for l in lams])
R = 400 if not QUICK else 100
rng = np.random.default_rng(1)
mse_mc = np.zeros_like(lams)
for _ in range(R):
    yy = Xs @ beta_star + rng.normal(0, np.sqrt(sigma2), len(ylog1))
    uty = U.T @ yy
    for i, l in enumerate(lams):
        bh = Vt.T @ (dsv * uty / (dsv**2 + l))
        mse_mc[i] += np.sum((bh - beta_star) ** 2) / R
mse_ols = sigma2 * np.sum(1 / dsv**2)
lam_hk = 2 * sigma2 / np.max(alpha**2)
lam_opt = lams[np.argmin(mse_th)]
theory = dict(sigma2=float(sigma2), mse_ols=float(mse_ols), lam_hk_bound=float(lam_hk),
              lam_opt=float(lam_opt), mse_opt=float(mse_th.min()),
              mc_max_rel_err=float(np.max(np.abs(mse_mc - mse_th) / mse_th)),
              all_below_ols_in_hk_region=bool(np.all(np.array([mse_theory(l) for l in np.linspace(1e-6, lam_hk, 200)[1:]]) < mse_ols)))
print(theory)

fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.axvspan(lams[0], lam_hk, color=PAL[2], alpha=0.12, linewidth=0, label=r"guaranteed region $\lambda<2\sigma^2/\alpha^2_{\max}$")
ax.plot(lams, mse_th, color=PAL[0], label="exact MSE (Thm 2)")
ax.plot(lams, mse_mc, "o", ms=3, color=PAL[1], label=f"Monte Carlo ({R} reps)")
ax.axhline(mse_ols, color=MUTED, lw=1, ls="--", label="OLS MSE")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$\lambda$"); ax.set_ylabel(r"$E\|\hat\beta_\lambda-\beta^*\|^2$")
ax.legend(fontsize=7, loc="upper left")
savefig(fig, "fig_theory_mse")

# %%
# (b) condition number and perturbation bound on all three designs
cond_rows, pert_rows = [], []
fig, axes = plt.subplots(1, 2, figsize=(8, 3.1))
for j, (k, d) in enumerate(DS.items()):
    des = Design().fit(d["num_lin"], d["cat"])
    X = des.transform(d["num_lin"], d["cat"])
    n = X.shape[0]
    mu = np.asarray(X.mean(0)).ravel()
    G = (X.T @ X).toarray() - n * np.outer(mu, mu)          # centered Gram
    ev = np.clip(np.linalg.eigvalsh(G), 0, None)
    lam_grid = n * np.logspace(-7, -0.5, 40)
    kappa = (ev.max() + lam_grid) / (ev.min() + lam_grid)
    axes[0].plot(lam_grid / n, kappa, color=PAL[j], label=NAMES[k])
    cond_rows.append(dict(dataset=k, p=G.shape[0], kappa_ols=float(ev.max() / max(ev.min(), 1e-300)),
                          kappa_at_1e4=float((ev.max() + 1e-4 * n) / (ev.min() + 1e-4 * n))))
    # perturbation: ||A^{-1} X^T W delta|| / ||delta|| vs 1/(2 sqrt(lam))
    rng = np.random.default_rng(j)
    Xc = (X.toarray() - mu) if n < 20000 else None
    ratios = []
    for lam_rel in np.logspace(-6, -1, 8):
        lam = lam_rel * n
        if Xc is None:   # large set: work in the Gram eigenbasis with the exact sup over delta
            ratio = np.max(np.sqrt(ev) / (ev + lam))
        else:
            Xd = np.asarray(Xc)
            A = Xd.T @ Xd + lam * np.eye(Xd.shape[1])
            M = np.linalg.solve(A, Xd.T)
            ratio = np.linalg.norm(M, 2)                  # sup over delta of ||M delta||/||delta||
        pert_rows.append(dict(dataset=k, lam=lam, ratio=float(ratio), bound=float(1 / (2 * np.sqrt(lam)))))
pr = pd.DataFrame(pert_rows)
for j, k in enumerate(DS):
    q = pr[pr.dataset == k]
    axes[1].plot(q.lam, q.ratio, "o-", ms=3, color=PAL[j], label=f"{NAMES[k]} (observed)")
axes[1].plot(pr.lam.sort_values(), 1 / (2 * np.sqrt(pr.lam.sort_values())), color=MUTED, ls="--", lw=1.2,
             label=r"bound $1/(2\sqrt{\lambda})$")
axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_xlabel(r"$\lambda/n$")
axes[0].set_ylabel(r"$\kappa_2(X^\top X+\lambda I)$"); axes[0].legend(fontsize=7)
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel(r"$\lambda$")
axes[1].set_ylabel(r"$\sup_\delta\|\Delta\hat\beta\|/\|\delta\|$"); axes[1].legend(fontsize=7)
savefig(fig, "fig_theory_stability")
pd.DataFrame(cond_rows).to_csv(f"{TAB}/condition_numbers.csv", index=False)
print(pd.DataFrame(cond_rows)); print("bound violated:", bool((pr.ratio > pr.bound * (1 + 1e-9)).any()))
theory["perturbation_bound_violated"] = bool((pr.ratio > pr.bound * (1 + 1e-9)).any())

# %%
# (c) exact leave-one-out identity on D1 (weighted generalized ridge, fixed W)
des = Design().fit(d1["num_lin"], d1["cat"])
X1 = sp.hstack([sp.csr_matrix(np.ones((len(ylog1), 1))), des.transform(d1["num_lin"], d1["cat"])]).toarray()
yl = np.log(d1["price"])
w = np.random.default_rng(3).uniform(0.3, 1.0, len(yl))
lam = np.concatenate([[0], np.where(des.groups == 0, 1.0, 0.5)])
A = X1.T @ (w[:, None] * X1) + np.diag(lam)
beta = np.linalg.solve(A, X1.T @ (w * yl))
e = yl - X1 @ beta
h = w * np.einsum("ij,ji->i", X1, np.linalg.solve(A, X1.T))
loo_formula = e / (1 - h)
loo_brute = np.empty_like(yl)
for i in range(len(yl)):
    m = np.ones(len(yl), bool); m[i] = False
    Ai = X1[m].T @ (w[m, None] * X1[m]) + np.diag(lam)
    bi = np.linalg.solve(Ai, X1[m].T @ (w[m] * yl[m]))
    loo_brute[i] = yl[i] - X1[i] @ bi
theory["loo_identity_max_abs_err"] = float(np.max(np.abs(loo_formula - loo_brute)))
print("LOO identity max |error| =", theory["loo_identity_max_abs_err"])

# %% [markdown]
# ## 5. Benchmark protocol
# * D1: 5-fold CV repeated 5× (25 folds); D2: 5-fold CV; D3: 3-fold CV (≈200k training rows per fold).
# * All models are fitted on **log price**, except the two "paper" baselines that reproduce the original manuscript
#   (raw price, raw features). Metrics are reported on the original price scale (R², RMSE, MAE, MAPE) and log scale.
# * Inside every training fold a 10% validation split is held out and used **identically** by all models that need
#   tuning (λ/α grid for linear baselines, early stopping for GBMs and Stage 2). RGR selects its penalties by GCV.

# %%
def metrics(y_true_price, pred_log):
    pred = np.exp(np.clip(pred_log, -20, 20))
    yt = y_true_price
    ss = np.sum((yt - yt.mean()) ** 2)
    lyt = np.log(yt)
    return dict(R2=1 - np.sum((yt - pred) ** 2) / ss, RMSE=float(np.sqrt(np.mean((yt - pred) ** 2))),
                MAE=float(np.mean(np.abs(yt - pred))), MAPE=float(100 * np.mean(np.abs(yt - pred) / yt)),
                R2_log=1 - np.sum((lyt - pred_log) ** 2) / np.sum((lyt - lyt.mean()) ** 2),
                RMSE_log=float(np.sqrt(np.mean((lyt - pred_log) ** 2))))

def tree_frame(d, idx_fit, rows, max_levels=500):
    """Tree features: raw numerics + pandas categories with levels learned on the fitting rows."""
    T = d["tree_num"].iloc[rows].reset_index(drop=True).copy()
    for c in d["cat"].columns:
        vc = d["cat"][c].iloc[idx_fit].value_counts()
        lev = list(vc[vc >= 3].index[:max_levels])
        s = d["cat"][c].iloc[rows].where(d["cat"][c].iloc[rows].isin(lev), "__other__")
        T[c] = pd.Categorical(s.values, categories=lev + ["__other__"])
    return T

def tune_holdout(make, grid, Xtr, ytr, Xva, yva):
    best = (np.inf, None)
    for g in grid:
        m = make(g).fit(Xtr, ytr)
        e = np.mean((m.predict(Xva) - yva) ** 2)
        if e < best[0]:
            best = (e, g)
    return best[1]

ALL_MODELS = ["MLR (paper)", "Ridge (paper)", "OLS-log", "Ridge-log", "Lasso-log", "ElasticNet-log", "Huber-log",
              "KNN", "MLP", "RandomForest", "XGBoost", "LightGBM",
              "Ridge-GCV", "GR", "RGR", "Ridge-RB", "RGR-RB"]

def run_fold(d, tr, te, models, seed=SEED):
    """Fit all requested models on rows `tr`, evaluate on rows `te`. Returns {model: (pred_log, seconds)}."""
    y = np.log(d["price"])
    tr_in, va_in = train_test_split(np.arange(len(tr)), test_size=0.1, random_state=seed)
    tr_a, va_a = tr[tr_in], tr[va_in]
    out = {}
    # linear design (fitted on full training fold)
    des = Design().fit(d["num_lin"].iloc[tr], d["cat"].iloc[tr])
    Xall = des.transform(d["num_lin"], d["cat"])
    Xtr, Xte = Xall[tr], Xall[te]
    # trees: one frame over tr ∪ te with levels from tr
    rows = np.concatenate([tr, te])
    T = tree_frame(d, tr, rows)
    Ttr, Tte = T.iloc[: len(tr)].reset_index(drop=True), T.iloc[len(tr):].reset_index(drop=True)
    n = len(tr)
    big = n > 50000

    def timed(name, fn):
        if name in models:
            t0 = time.time(); p = fn(); out[name] = (p, time.time() - t0)

    # --- paper baselines: raw price, raw numeric + low-card dummies
    def paper_X():
        pd_ = Design(max_levels=50).fit(d["paper_num"].iloc[tr], d["paper_cat"].iloc[tr])
        Xp = pd_.transform(d["paper_num"], d["paper_cat"])
        return Xp[tr], Xp[te]
    if "MLR (paper)" in models or "Ridge (paper)" in models:
        Xp_tr, Xp_te = paper_X()
        ytr_raw = d["price"][tr]
    timed("MLR (paper)", lambda: np.log(np.maximum(LinearRegression().fit(Xp_tr, ytr_raw).predict(Xp_te), 1e-3)))
    def ridge_paper():
        a = tune_holdout(lambda a: Ridge(alpha=a), np.logspace(-3, 3, 13), Xp_tr[tr_in], ytr_raw[tr_in],
                         Xp_tr[va_in], ytr_raw[va_in])
        return np.log(np.maximum(Ridge(alpha=a).fit(Xp_tr, ytr_raw).predict(Xp_te), 1e-3))
    timed("Ridge (paper)", ridge_paper)

    ytr = y[tr]
    def ols():
        Xd = sp.hstack([sp.csr_matrix(np.ones((n, 1))), Xtr]).tocsc()
        coef = sp.linalg.lsqr(Xd, ytr, atol=1e-10, btol=1e-10, iter_lim=5000)[0]
        return coef[0] + Xte @ coef[1:]
    timed("OLS-log", ols)
    def sk_tuned(make, grid):
        g = tune_holdout(make, grid, Xtr[tr_in], ytr[tr_in], Xtr[va_in], ytr[va_in])
        return make(g).fit(Xtr, ytr).predict(Xte)
    timed("Ridge-log", lambda: sk_tuned(lambda a: Ridge(alpha=a), np.logspace(-3, 4, 15)))
    timed("Lasso-log", lambda: sk_tuned(lambda a: Lasso(alpha=a, max_iter=5000), np.logspace(-5, -1, 9)))
    timed("ElasticNet-log", lambda: sk_tuned(lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=5000),
                                             np.logspace(-5, -1, 9)))
    def huber_sk():
        Xd = Xtr.toarray() if not big else Xtr
        a = 1e-4 * (1 if not big else 1)
        m = HuberRegressor(epsilon=1.35, alpha=a, max_iter=300 if not big else 100).fit(Xd, ytr)
        return m.predict(Xte.toarray() if not big else Xte)
    timed("Huber-log", huber_sk)
    def knn():
        sub = np.arange(n) if n <= 60000 else np.random.default_rng(seed).choice(n, 60000, replace=False)
        ks = [3, 5, 10, 20]
        sub_in = sub[np.isin(sub, tr_in)] if n <= 60000 else sub
        # tune k on validation
        best = (np.inf, 5)
        for k_ in ks:
            m = KNeighborsRegressor(n_neighbors=k_, weights="distance", n_jobs=-1).fit(Xtr[np.setdiff1d(sub_in, va_in)], ytr[np.setdiff1d(sub_in, va_in)])
            vv = va_in[:5000]
            e = np.mean((m.predict(Xtr[vv]) - ytr[vv]) ** 2)
            if e < best[0]: best = (e, k_)
        return KNeighborsRegressor(n_neighbors=best[1], weights="distance", n_jobs=-1).fit(Xtr[sub], ytr[sub]).predict(Xte)
    timed("KNN", knn)
    def mlp():
        mu_, sd_ = ytr.mean(), ytr.std()
        m = MLPRegressor(hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=min(256, n), learning_rate_init=1e-3,
                         max_iter=300 if not big else 40, early_stopping=True, validation_fraction=0.1,
                         n_iter_no_change=10, random_state=seed)
        m.fit(Xtr, (ytr - mu_) / sd_)
        return mu_ + sd_ * m.predict(Xte)
    timed("MLP", mlp)
    def rf():
        Ttr_c = Ttr.apply(lambda s: s.cat.codes if hasattr(s, "cat") else s)
        Tte_c = Tte.apply(lambda s: s.cat.codes if hasattr(s, "cat") else s)
        m = RandomForestRegressor(n_estimators=300 if not big else 100, min_samples_leaf=1 if not big else 3,
                                  max_features=0.5, max_samples=None if not big else 0.3, n_jobs=-1, random_state=seed)
        return m.fit(Ttr_c, ytr).predict(Tte_c)
    timed("RandomForest", rf)
    def xgbm():
        m = xgb.XGBRegressor(n_estimators=3000, learning_rate=0.05, max_depth=4 if n < 1000 else (6 if not big else 8),
                             subsample=0.8, colsample_bytree=0.8, min_child_weight=1 if n < 1000 else 5,
                             tree_method="hist", device=XGB_DEVICE, enable_categorical=True, max_cat_to_onehot=1,
                             early_stopping_rounds=100, random_state=seed, n_jobs=-1, verbosity=0)
        m.fit(Ttr.iloc[tr_in], ytr[tr_in], eval_set=[(Ttr.iloc[va_in], ytr[va_in])], verbose=False)
        return m.predict(Tte)
    timed("XGBoost", xgbm)
    def lgbm():
        m = lgb.LGBMRegressor(**lgb_params(n))
        m.fit(Ttr.iloc[tr_in], ytr[tr_in], eval_set=[(Ttr.iloc[va_in], ytr[va_in])],
              callbacks=[lgb.early_stopping(100, verbose=False)])
        return m.predict(Tte)
    timed("LightGBM", lgbm)
    # --- proposed family (ablation ladder)
    g = des.groups
    timed("Ridge-GCV", lambda: RGR(groups=False, huber=False).fit(Xtr, ytr, g).predict(Xte))
    timed("GR", lambda: RGR(groups=True, huber=False).fit(Xtr, ytr, g).predict(Xte))
    def rgr():
        m = RGR(groups=True, huber=True).fit(Xtr, ytr, g)
        out["_rgr_model"] = m
        return m.predict(Xte)
    timed("RGR", rgr)
    # hybrid: stage-1 on 90% inner-train, stage-2 early-stopped on 10% inner-val (same split as GBMs)
    Xl_fold = Xtr; Tt_fold = Ttr
    def hybrid(huber):
        m = RGRRB(huber=huber, groups=huber).fit(Xl_fold, Tt_fold, ytr, g, tr_in, va_in)
        if huber:
            out["_hyb_model"] = (m, des)
        return m.predict(Xte, Tte)
    timed("Ridge-RB", lambda: hybrid(False))
    timed("RGR-RB", lambda: hybrid(True))
    return out

# %%
def make_folds(k, n):
    if k == "D1":
        return list(RepeatedKFold(n_splits=5, n_repeats=5 if not QUICK else 1, random_state=SEED).split(np.arange(n)))
    if k == "D2":
        return list(KFold(5, shuffle=True, random_state=SEED).split(np.arange(n)))
    return list(KFold(3, shuffle=True, random_state=SEED).split(np.arange(n)))

def iqr_mask(price):
    q1, q3 = np.percentile(price, [25, 75]); iqr = q3 - q1
    return (price >= q1 - 1.5 * iqr) & (price <= q3 + 1.5 * iqr)

# %% [markdown]
# ## 6. Experiment E1 – main benchmark (no outlier removal) and E2 – outlier protocols
# * **Protocol A** – no outlier removal (main results).
# * **Protocol B** – IQR removal on the *training* fold only; test fold left intact (honest).
# * **Protocol C** – IQR removal on both training and test folds (what the original manuscript did; optimistic).

# %%
OUTLIER_MODELS = ["MLR (paper)", "Ridge-log", "Huber-log", "RandomForest", "XGBoost", "LightGBM", "RGR", "RGR-RB"]
records, fitted = [], {}
for k, d in DS.items():
    n = len(d["price"]); folds = make_folds(k, n)
    keep_all = iqr_mask(d["price"])
    print(f"{k}: n={n}, folds={len(folds)}, IQR flags {np.sum(~keep_all)} ({100*np.mean(~keep_all):.1f}%)")
    for fi, (tr, te) in enumerate(folds):
        t0 = time.time()
        for proto in (["A", "B", "C"] if (k != "D3" or fi == 0) else ["A"]):
            models = ALL_MODELS if proto == "A" else OUTLIER_MODELS
            if proto == "A":
                tr_p, te_p = tr, te
            else:
                km = iqr_mask(d["price"][tr])
                tr_p = tr[km]
                if proto == "B":
                    te_p = te
                else:
                    q1, q3 = np.percentile(d["price"][tr], [25, 75]); iq = q3 - q1
                    pt = d["price"][te]
                    te_p = te[(pt >= q1 - 1.5 * iq) & (pt <= q3 + 1.5 * iq)]
            ck = f"{CKPT}/{k}_fold{fi}_{proto}.csv"
            ck_fit = f"{CKPT}/fitted_{k}.pkl"
            if os.path.exists(ck) and (not (proto == "A" and fi == 0) or os.path.exists(ck_fit)):
                records.extend(pd.read_csv(ck).to_dict("records"))      # resume: already computed
                if proto == "A" and fi == 0:
                    with open(ck_fit, "rb") as fh:
                        fitted[k] = pickle.load(fh)
                print(f"  fold {fi} protocol {proto}: loaded from checkpoint")
                continue
            res = run_fold(d, tr_p, te_p, models, seed=SEED + fi)
            if proto == "A" and fi == 0:
                fitted[k] = (res.get("_rgr_model"), res.get("_hyb_model"))
                with open(ck_fit, "wb") as fh:
                    pickle.dump(fitted[k], fh)
            new_rec = []
            for mname, val in res.items():
                if mname.startswith("_"):
                    continue
                pred, sec = val
                m = metrics(d["price"][te_p], pred)
                new_rec.append(dict(dataset=k, fold=fi, protocol=proto, model=mname, seconds=sec,
                                    n_train=len(tr_p), n_test=len(te_p), **m))
            pd.DataFrame(new_rec).to_csv(ck, index=False)
            records.extend(new_rec)
        print(f"  fold {fi} done in {time.time()-t0:.0f}s")
    pd.DataFrame(records).to_csv(f"{TAB}/all_fold_results.csv", index=False)
res_df = pd.DataFrame(records)

# %%
def mean_sd_table(df, metric_cols=("R2", "RMSE", "MAE", "MAPE", "RMSE_log", "seconds")):
    g = df.groupby(["dataset", "model"])
    t = g[list(metric_cols)].agg(["mean", "std"])
    return t
A = res_df[res_df.protocol == "A"]
main_tab = mean_sd_table(A)
main_tab.to_csv(f"{TAB}/main_benchmark.csv")
for k in DS:
    print("\n", NAMES[k]); print(main_tab.loc[k].sort_values(("RMSE", "mean")).round(4)[["R2", "RMSE", "MAE", "MAPE", "RMSE_log"]])

# %% [markdown]
# ### Statistical tests
# Friedman test over all (dataset, fold) blocks on RMSE (price scale), average ranks, and one-sided Wilcoxon
# signed-rank tests of RGR-RB against every competitor on the per-fold relative RMSE.

# %%
piv = A.pivot_table(index=["dataset", "fold"], columns="model", values="RMSE")
piv = piv[ALL_MODELS]
ranks = piv.rank(axis=1)
avg_rank = ranks.mean().sort_values()
fr = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
wil = []
for c in piv.columns:
    if c == "RGR-RB":
        continue
    rel = (piv[c] - piv["RGR-RB"]) / piv["RGR-RB"]
    try:
        p = stats.wilcoxon(rel, alternative="greater").pvalue
    except ValueError:
        p = np.nan
    wins = int((piv["RGR-RB"] < piv[c]).sum())
    wil.append(dict(competitor=c, mean_rel_rmse_gain_pct=100 * rel.mean(), wins=wins, blocks=len(rel), p_value=p))
wil = pd.DataFrame(wil).sort_values("mean_rel_rmse_gain_pct")
k_models, N_blocks = piv.shape[1], piv.shape[0]
q_alpha = stats.studentized_range.ppf(0.95, k_models, np.inf) / np.sqrt(2)  # Nemenyi (Demsar 2006)
CD = q_alpha * np.sqrt(k_models * (k_models + 1) / (6 * N_blocks))
stat_info = dict(friedman_chi2=float(fr.statistic), friedman_p=float(fr.pvalue), blocks=int(N_blocks), CD=float(CD))
print(stat_info); print(avg_rank.round(2)); print(wil.round(4))
avg_rank.to_csv(f"{TAB}/average_ranks.csv"); wil.to_csv(f"{TAB}/wilcoxon.csv", index=False)
# per-dataset average ranks
rank_ds = ranks.groupby(level=0).mean().T
rank_ds.to_csv(f"{TAB}/average_ranks_per_dataset.csv")

# %%
# Figure: RMSE_log per dataset (mean ± sd across folds), models sorted by overall rank
fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
order = list(avg_rank.index[::-1])
for j, k in enumerate(DS):
    t = main_tab.loc[k]
    m_ = t[("RMSE_log", "mean")].reindex(order); s_ = t[("RMSE_log", "std")].reindex(order)
    cols = [PAL[1] if o in ("RGR-RB", "RGR") else (PAL[0] if o in ("LightGBM", "XGBoost", "RandomForest") else MUTED) for o in order]
    axes[j].hlines(range(len(order)), m_.min() * 0.9, m_, color=GRID, lw=1)
    axes[j].errorbar(m_, range(len(order)), xerr=s_, fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
    axes[j].scatter(m_, range(len(order)), c=cols, s=28, zorder=3, edgecolor="white", linewidth=0.8)
    axes[j].set_title(NAMES[k]); axes[j].set_xlabel("RMSE (log price)")
    axes[j].set_xscale("log")
    axes[j].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[j].xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    axes[j].set_xticks([0.15, 0.2, 0.3, 0.5, 1.0, 2.0])
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(order)
savefig(fig, "fig_benchmark_rmse_log")

# Critical-difference style plot of average ranks
fig, ax = plt.subplots(figsize=(7, 3.6))
ar = avg_rank.sort_values()
ax.barh(range(len(ar)), ar.values, color=[PAL[1] if i in ("RGR-RB", "RGR") else PAL[0] for i in ar.index], height=0.6)
ax.set_yticks(range(len(ar))); ax.set_yticklabels(ar.index); ax.invert_yaxis()
ax.axvline(ar.iloc[0] + CD, color=MUTED, ls="--", lw=1.2, label=f"best rank + CD ({CD:.2f})")
ax.set_xlabel(f"average rank over {N_blocks} folds (lower is better)"); ax.legend(fontsize=8, loc="upper right")
savefig(fig, "fig_average_ranks")

# %%
# Outlier protocols table + figure
O = res_df[res_df.model.isin(OUTLIER_MODELS)]
otab = O.groupby(["dataset", "protocol", "model"])[["R2", "RMSE", "RMSE_log", "n_train", "n_test"]].mean()
otab.to_csv(f"{TAB}/outlier_protocols.csv")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for j, k in enumerate(DS):
    for pi, proto in enumerate(["A", "B", "C"]):
        v = otab.loc[(k, proto)].reindex(OUTLIER_MODELS)["R2"]
        axes[j].bar(np.arange(len(OUTLIER_MODELS)) + (pi - 1) * 0.27, v.values, width=0.25, color=PAL[pi],
                    label={"A": "A: no removal", "B": "B: IQR on train only", "C": "C: IQR on train+test"}[proto])
    axes[j].set_xticks(range(len(OUTLIER_MODELS))); axes[j].set_xticklabels(OUTLIER_MODELS, rotation=60, ha="right", fontsize=7)
    axes[j].set_title(NAMES[k]); axes[j].set_ylim(max(0, otab.loc[k]["R2"].min() - 0.1), 1.0)
axes[0].set_ylabel("R² (price scale)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.06))
savefig(fig, "fig_outlier_protocols")
print(otab.round(4))

# %% [markdown]
# ## 7. Experiment E3 – age-shift extrapolation
# Train on older cars, test on the newest 15% (lowest age). Tree ensembles cannot extrapolate beyond the training
# range, whereas the linear depreciation backbone of RGR-RB can.

# %%
SHIFT_MODELS = ["MLR (paper)", "Ridge-log", "Huber-log", "MLP", "RandomForest", "XGBoost", "LightGBM", "RGR", "Ridge-RB", "RGR-RB"]
shift_rec = []
for k, d in DS.items():
    age = d["num_lin"]["age"].values
    thr = np.quantile(age, 0.15)
    te = np.where(age <= thr)[0]; tr = np.where(age > thr)[0]
    if len(te) < 30:
        continue
    ck = f"{CKPT}/{k}_age_shift.csv"
    if os.path.exists(ck):
        shift_rec.extend(pd.read_csv(ck).to_dict("records")); print(k, "age shift: loaded from checkpoint"); continue
    res = run_fold(d, tr, te, SHIFT_MODELS)
    new_rec = []
    for mname, val in res.items():
        if mname.startswith("_"):
            continue
        new_rec.append(dict(dataset=k, model=mname, n_train=len(tr), n_test=len(te), age_thr=thr,
                            **metrics(d["price"][te], val[0])))
    pd.DataFrame(new_rec).to_csv(ck, index=False)
    shift_rec.extend(new_rec)
shift_df = pd.DataFrame(shift_rec)
shift_df.to_csv(f"{TAB}/age_shift.csv", index=False)
print(shift_df.pivot(index="model", columns="dataset", values="RMSE_log").round(4))

fig, ax = plt.subplots(figsize=(6.5, 3.2))
pv = shift_df.pivot(index="model", columns="dataset", values="RMSE_log").reindex(SHIFT_MODELS)
for j, k in enumerate(pv.columns):
    ax.bar(np.arange(len(pv)) + (j - 1) * 0.27, pv[k].values, width=0.25, color=PAL[j], label=NAMES[k])
ax.set_xticks(range(len(pv))); ax.set_xticklabels(pv.index, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("RMSE (log price), newest 15%"); ax.legend(fontsize=8)
savefig(fig, "fig_age_shift")

# %% [markdown]
# ## 8. Interpretability and convergence of the fitted RGR-RB (fold 1 of each dataset)

# %%
interp = []
fig, axes = plt.subplots(1, 3, figsize=(10, 3))
for j, k in enumerate(DS):
    rgr_m, (hyb, des) = fitted[k]
    d = DS[k]
    # IRLS monotone descent (Theorem 5)
    h1, h2 = np.array(rgr_m.hist_[0]), np.array(rgr_m.hist_[1])
    axes[j].plot(np.arange(len(h1)), h1 - h1.min() + 1e-12, "o-", ms=3, color=PAL[j], label="run 1 (GCV penalties)")
    axes[j].plot(np.arange(len(h2)) + len(h1), h2 - h2.min() + 1e-12, "s-", ms=3, color=PAL[j], alpha=0.55,
                 label="run 2 (re-selected penalties)")
    axes[j].axvline(len(h1) - 0.5, color=MUTED, lw=0.8, ls=":")
    axes[j].legend(fontsize=7)
    axes[j].set_yscale("log"); axes[j].set_xlabel("IRLS iteration"); axes[j].set_title(NAMES[k])
    mono = bool(np.all(np.diff(rgr_m.hist_[0]) <= 1e-9 * abs(rgr_m.hist_[0][0])) and
                np.all(np.diff(rgr_m.hist_[1]) <= 1e-9 * abs(rgr_m.hist_[1][0])))
    # implied depreciation from the backbone: average d log p / d age at observed ages
    a_mu, a_sd = des.mu["age"], des.sd["age"]; a2_mu, a2_sd = des.mu["age2"], des.sd["age2"]
    cn = des.colnames
    b_age = hyb.lin.coef_[1 + cn.index("age")] / a_sd
    b_age2 = hyb.lin.coef_[1 + cn.index("age2")] / a2_sd
    ages = d["num_lin"]["age"].values
    slope = b_age + 2 * b_age2 * ages
    dep_rate = 100 * (1 - np.exp(np.mean(slope)))
    b_km = hyb.lin.coef_[1 + cn.index("log_km")] / des.sd["log_km"]
    # linear share of explained variance on the full data
    Xl = des.transform(d["num_lin"], d["cat"])
    tr0 = make_folds(k, len(d["price"]))[0][0]
    T = tree_frame(d, tr0, np.arange(len(d["price"])))
    yl = np.log(d["price"])
    f_lin = hyb.predict(Xl, T, part="linear"); f_full = hyb.predict(Xl, T)
    var_lin = 1 - np.var(yl - f_lin) / np.var(yl); var_full = 1 - np.var(yl - f_full) / np.var(yl)
    interp.append(dict(dataset=k, lambda_num_over_n=hyb.lin.lam_[1:][des.groups == 0][0] / len(hyb.lin.w_),
                       lambda_cat_over_n=hyb.lin.lam_[1:][des.groups == 1][0] / len(hyb.lin.w_),
                       huber_c=(hyb.lin.c_ if hyb.lin.c_ is not None else np.nan), frac_downweighted=float(np.mean(hyb.lin.w_ < 1)),
                       irls_iters=len(rgr_m.hist_[0]) + len(rgr_m.hist_[1]) - 2, irls_monotone=mono,
                       annual_depreciation_pct=dep_rate, km_elasticity=b_km,
                       R2log_linear_part=var_lin, R2log_full=var_full,
                       delta_selected=hyb.delta_, stage2_loss=hyb.loss_, eta_star=hyb.eta_,
                       boosting_used=bool(hyb.use_gbm_), n_trees=int(hyb.gbm.best_iteration_ or 0) if hyb.use_gbm_ else 0))
axes[0].set_ylabel(r"$J(\beta^{(t)})-\min_t J$ (per run)")
savefig(fig, "fig_irls_convergence")
interp = pd.DataFrame(interp); interp.to_csv(f"{TAB}/interpretability.csv", index=False)
interp.T

# %%
# Coefficient table of the auditable backbone (D2), numeric terms on original scale
rgr_m, (hyb, des) = fitted["D2"]
cn = des.colnames
coef = pd.Series(hyb.lin.coef_[1:], index=cn)
num_coef = coef[[c for c in des.mu.index]] / des.sd
top_cat = coef[[c for c in cn if c.startswith(("brand=", "fuel=", "transmission=", "seller="))]].sort_values()
coef_tab = pd.concat([num_coef.rename("coef (per unit)"), top_cat.rename("coef (per unit)")])
coef_tab.to_csv(f"{TAB}/backbone_coefficients_D2.csv")
print(num_coef.round(4)); print(top_cat.round(3))

# Predicted vs actual (first fold, D2 & D3)
fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.4))
for j, k in enumerate(["D2", "D3"]):
    d = DS[k]; folds = make_folds(k, len(d["price"])); tr, te = folds[0]
    _, (hyb, des) = fitted[k]
    Xl = des.transform(d["num_lin"].iloc[te], d["cat"].iloc[te])
    T = tree_frame(d, tr, te)
    p = np.exp(hyb.predict(Xl, T)); yt = d["price"][te]
    sub = np.random.default_rng(0).choice(len(te), min(5000, len(te)), replace=False)
    axes[j].scatter(yt[sub], p[sub], s=4, alpha=0.35, color=PAL[0], linewidth=0)
    lim = [min(yt.min(), p.min()), max(yt.max(), p.max())]
    axes[j].plot(lim, lim, color=MUTED, lw=1, ls="--")
    axes[j].set_xscale("log"); axes[j].set_yscale("log")
    axes[j].set_xlabel(f"actual price ({d['unit']})"); axes[j].set_ylabel("RGR-RB prediction"); axes[j].set_title(NAMES[k])
savefig(fig, "fig_pred_vs_actual")

# %%
with open(f"{TAB}/theory_checks.json", "w") as f:
    json.dump(theory, f, indent=2)
with open(f"{TAB}/stat_tests.json", "w") as f:
    json.dump(stat_info, f, indent=2)
print(json.dumps(theory, indent=2)); print(json.dumps(stat_info, indent=2))
print("All outputs written to", OUT)

# %% [markdown]
# ## 9. Export LaTeX tables and `numbers.tex` for the Overleaf project
# After a new run (e.g. on GPU), copy `outputs/latex/numbers.tex`, `outputs/latex/tables/*.tex` and
# `outputs/figures/*.pdf` into the Overleaf project (replace the files of the same names) so that every number
# and table in the paper matches this run.

# %%
"""Turn notebook outputs (CSV/JSON) into LaTeX tables + a numbers.tex macro file for the paper."""
import json, sys, os, shutil
import numpy as np, pandas as pd

OUT = OUT                    # outputs dir of this notebook
DST = f"{OUT}/latex"         # upload these into the Overleaf project
T = f"{OUT}/tables"
os.makedirs(f"{DST}/tables", exist_ok=True)
NAMES = {"D1": "CarDekho-301", "D2": "CarDekho-15k", "D3": "Craigslist-US"}
ORDER = ["MLR (paper)", "Ridge (paper)", "OLS-log", "Ridge-log", "Lasso-log", "ElasticNet-log", "Huber-log",
         "KNN", "MLP", "RandomForest", "XGBoost", "LightGBM", "Ridge-GCV", "GR", "RGR", "Ridge-RB", "RGR-RB"]
LABEL = {m: m for m in ORDER}
LABEL.update({"RGR-RB": r"\textbf{RGR-RB (ours)}", "RGR": "RGR (ours, Stage 1)", "GR": "GR (ablation)",
              "Ridge-GCV": "Ridge-GCV (ablation)", "Ridge-RB": "Ridge-RB (ablation)",
              "MLR (paper)": "MLR (earlier version)", "Ridge (paper)": "Ridge (earlier version)", "KNN": "$k$-NN",
              "RandomForest": "Random forest"})
macros = {}

def w(name, s):
    s = s.replace("\\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\\begin{tabular}").replace("\\end{tabular}", "\\end{tabular}\\end{adjustbox}")
    open(f"{DST}/tables/{name}.tex", "w").write(s)

def sci(x, d=1):
    m, e = f"{x:.{d}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"

def fmt(x, d=3):
    if pd.isna(x):
        return "--"
    return f"{x:.{d}f}"

res = pd.read_csv(f"{T}/all_fold_results.csv")
A = res[res.protocol == "A"]
dsets = [k for k in ["D1", "D2", "D3"] if k in set(A.dataset)]

# ---- dataset table
summ = pd.read_csv(f"{T}/dataset_summary.csv").set_index("dataset")
raw_n = {"D1": 301, "D2": 15411, "D3": 426880}
market = {"D1": "India", "D2": "India", "D3": "USA"}
rows = []
for k in ["D1", "D2", "D3"]:
    s = summ.loc[k]
    rows.append(f"{NAMES[k]} & {market[k]} & {raw_n[k]:,} & {int(s['n']):,} & {int(s['n_num'])} & {int(s.n_cat)} & "
                f"{int(s.cat_levels):,} & {s['unit']} & {s['median']:.2f} & {s['skew']:.2f} & {s['kurt']:.1f} \\\\")
    macros[f"{'DOne DTwo DThree'.split()[int(k[1])-1]}N"] = f"{int(s['n']):,}".replace(",", "{,}")
w("tab_datasets", r"""\begin{table}[t]\centering\footnotesize
\caption{Datasets. ``Used'' is the number of listings after validity filtering (impossible values and exact duplicates only;
no statistical outlier removal). Skewness and excess kurtosis refer to the raw price.}\label{tab:datasets}
\begin{tabular}{@{}llrrrrrlrrr@{}}\toprule
Dataset & Market & Raw $n$ & Used $n$ & \#num & \#cat & Levels & Price unit & Median & Skew & Kurt.\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

# ---- main benchmark tables, one per dataset
g = A.groupby(["dataset", "model"])
mean, sd = g.mean(numeric_only=True), g.std(numeric_only=True)
for k in dsets:
    m, s = mean.loc[k].reindex(ORDER), sd.loc[k].reindex(ORDER)
    best = {c: (m[c].idxmax() if c in ("R2", "R2_log") else m[c].idxmin()) for c in ["R2", "RMSE", "MAE", "MAPE", "RMSE_log"]}
    lines = []
    for mod in ORDER:
        if mod not in m.index or pd.isna(m.loc[mod, "R2"]):
            continue
        cells = []
        for c, dgt in [("R2", 3), ("RMSE", 3), ("MAE", 3), ("MAPE", 2), ("RMSE_log", 4)]:
            v = f"{m.loc[mod, c]:.{dgt}f}"
            v = f"\\textbf{{{v}}}" if best[c] == mod else v
            cells.append(f"{v}\\,{{\\scriptsize$\\pm${s.loc[mod, c]:.{dgt}f}}}")
        cells.append(f"{m.loc[mod, 'seconds']:.2f}")
        sep = "\\midrule\n" if mod in ("OLS-log", "KNN", "Ridge-GCV") else ""
        lines.append(sep + LABEL[mod] + " & " + " & ".join(cells) + " \\\\")
    nf = A[A.dataset == k].fold.nunique()
    unit = summ.loc[k, "unit"]
    w(f"tab_main_{k}", f"""\\begin{{table}}[t]\\centering\\footnotesize
\\caption{{{NAMES[k]}: mean $\\pm$ s.d.\\ over {nf} cross-validation folds (no outlier removal). RMSE and MAE in {unit},
MAPE in \\%, RMSE$_{{\\log}}$ on log price; time = mean fit time in seconds. Best value per column in bold.}}\\label{{tab:main_{k}}}
\\begin{{tabular}}{{@{{}}lrrrrrr@{{}}}}\\toprule
Model & $R^2$ & RMSE & MAE & MAPE & RMSE$_{{\\log}}$ & Time\\\\\\midrule
""" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    for mod in ["RGR-RB", "LightGBM", "XGBoost", "MLR (paper)", "Ridge (paper)", "RGR", "MLP", "RandomForest", "Ridge-RB", "GR", "Ridge-log", "Huber-log"]:
        tag = mod.replace(" (paper)", "Paper").replace("-", "").replace(" ", "")
        for c, dgt in [("R2", 3), ("RMSE", 3), ("MAPE", 1), ("RMSE_log", 4), ("MAE", 3)]:
            macros[f"{k}{tag}{c.replace('_', '')}".replace("1", "One").replace("2", "Two").replace("3", "Three")] = f"{m.loc[mod, c]:.{dgt}f}"
    # rank of RGR-RB per metric
    for c in ["RMSE", "RMSE_log", "MAPE"]:
        r = int(m[c].rank().loc["RGR-RB"])
        macros[f"{k}RankRGRRB{c.replace('_', '')}".replace("1", "One").replace("2", "Two").replace("3", "Three")] = str(r)

# ---- ablation table
abl = ["Ridge-GCV", "GR", "RGR", "Ridge-RB", "RGR-RB", "LightGBM"]
desc = {"Ridge-GCV": "single $\\lambda$, $\\ell_2$", "GR": "+ group penalties", "RGR": "+ Huber ($\\delta$=1.345)",
        "Ridge-RB": "Ridge-GCV + RB + $\\eta^\\star$", "RGR-RB": "full model", "LightGBM": "trees only"}
lines = []
for mod in abl:
    cells = []
    for k in dsets:
        cells += [fmt(mean.loc[(k, mod), "RMSE_log"], 4), fmt(mean.loc[(k, mod), "RMSE"], 3)]
    lines.append(f"{mod} & {desc[mod]} & " + " & ".join(cells) + " \\\\")
hdr = " & ".join([f"\\multicolumn{{2}}{{c}}{{{NAMES[k]}}}" for k in dsets])
sub = " & ".join(["RMSE$_{\\log}$ & RMSE"] * len(dsets))
cm = " ".join([f"\\cmidrule(lr){{{3+2*i}-{4+2*i}}}" for i in range(len(dsets))])
w("tab_ablation", f"""\\begin{{table}}[t]\\centering\\footnotesize
\\caption{{Ablation of the components of RGR-RB (mean over folds, protocol A).}}\\label{{tab:ablation}}
\\begin{{tabular}}{{@{{}}ll{'rr'*len(dsets)}@{{}}}}\\toprule
 & & {hdr}\\\\ {cm}
Variant & Change & {sub}\\\\\\midrule
""" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

# ---- outlier protocols
O = res[res.model.isin(["MLR (paper)", "Ridge-log", "Huber-log", "RandomForest", "XGBoost", "LightGBM", "RGR", "RGR-RB"])]
og = O.groupby(["dataset", "protocol", "model"]).mean(numeric_only=True)
mods = ["MLR (paper)", "Ridge-log", "Huber-log", "RandomForest", "XGBoost", "LightGBM", "RGR", "RGR-RB"]
lines = []
for k in dsets:
    ntr = {p: og.loc[(k, p)]["n_test"].mean() for p in "ABC" if (k, p) in og.index}
    lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{NAMES[k]}}}}}\\\\")
    for mod in mods:
        cells = []
        for metric in ["R2", "RMSE_log"]:
            for p in "ABC":
                v = og.loc[(k, p, mod), metric] if (k, p, mod) in og.index else np.nan
                cells.append(fmt(v, 3 if metric == "R2" else 4))
        lines.append(f"\\quad {LABEL[mod]} & " + " & ".join(cells) + " \\\\")
w("tab_outlier", r"""\begin{table}[t]\centering\footnotesize
\caption{Outlier protocols. A: no removal; B: IQR rule applied to the training fold only, evaluation on the full test fold;
C: IQR rule applied to training \emph{and} test folds (protocol of the earlier version). Mean over folds
(Craigslist-US: first fold).}\label{tab:outlier}
\begin{tabular}{@{}lrrrrrr@{}}\toprule
 & \multicolumn{3}{c}{$R^2$ (price)} & \multicolumn{3}{c}{RMSE$_{\log}$}\\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}
Model & A & B & C & A & B & C\\\midrule
""" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
for k in dsets:
    kk = k.replace("1", "One").replace("2", "Two").replace("3", "Three")
    for mod in ["MLR (paper)", "RGR-RB", "LightGBM"]:
        tag = mod.replace(" (paper)", "Paper").replace("-", "")
        for p in "ABC":
            if (k, p, mod) in og.index:
                macros[f"{kk}Out{p}{tag}RTwo"] = fmt(og.loc[(k, p, mod), "R2"], 3)

# ---- statistics
if os.path.exists(f"{T}/average_ranks.csv"):
    ar = pd.read_csv(f"{T}/average_ranks.csv", index_col=0).iloc[:, 0]
    ard = pd.read_csv(f"{T}/average_ranks_per_dataset.csv", index_col=0)
    wil = pd.read_csv(f"{T}/wilcoxon.csv").set_index("competitor")
    st = json.load(open(f"{T}/stat_tests.json"))
    bal = ard.mean(axis=1)
    macros["BalRankRGRRB"] = f"{bal['RGR-RB']:.2f}"; macros["BalRankPosRGRRB"] = str(int(bal.rank()['RGR-RB']))
    macros["BalBest"] = bal.idxmin(); macros["BalBestVal"] = f"{bal.min():.2f}"
    for kk_, col in zip(["DOne", "DTwo", "DThree"], ard.columns):
        macros[f"{kk_}RankRGRRBavg"] = f"{ard.loc['RGR-RB', col]:.2f}"
    lines = []
    for mod in ar.sort_values().index:
        rr = " & ".join(fmt(ard.loc[mod, k], 2) for k in ard.columns)
        if mod == "RGR-RB":
            wc = "-- & -- & --"
        else:
            p = wil.loc[mod, "p_value"]
            ps = "$<10^{-4}$" if p < 1e-4 else (f"${sci(p)}$" if p < 1e-2 else f"{p:.3f}")
            wc = f"{wil.loc[mod, 'mean_rel_rmse_gain_pct']:+.1f} & {int(wil.loc[mod, 'wins'])}/{int(wil.loc[mod, 'blocks'])} & {ps}"
        lines.append(f"{LABEL[mod]} & {ar[mod]:.2f} & {bal[mod]:.2f} & {rr} & {wc} \\\\")
    cols = " & ".join(NAMES[k] for k in ard.columns)
    w("tab_stats", f"""\\begin{{table}}[t]\\centering\\footnotesize
\\caption{{Average RMSE ranks (lower is better): pooled over all {st['blocks']} (dataset, fold) blocks, balanced (mean of the three
per-dataset average ranks, so that the 25 CarDekho-301 folds do not dominate), and per dataset; Friedman
$\\chi^2={st['friedman_chi2']:.1f}$, $p={sci(st['friedman_p'])}$; Nemenyi critical difference CD $={st['CD']:.2f}$. Right: relative RMSE
of each competitor w.r.t.\\ RGR-RB (positive = RGR-RB better), RGR-RB wins, and one-sided Wilcoxon signed-rank $p$-value.}}\\label{{tab:stats}}
\\begin{{tabular}}{{@{{}}lrr{'r'*len(ard.columns)}rrr@{{}}}}\\toprule
Model & Pooled & Balanced & {cols} & $\\Delta$RMSE (\\%) & Wins & $p$\\\\\\midrule
""" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    macros["FriedmanChi"] = f"{st['friedman_chi2']:.1f}"; macros["FriedmanP"] = sci(st["friedman_p"])
    macros["CD"] = f"{st['CD']:.2f}"; macros["Blocks"] = str(st["blocks"])
    macros["RankRGRRB"] = f"{ar['RGR-RB']:.2f}"; macros["RankPosRGRRB"] = str(int(ar.rank()['RGR-RB']))
    for mod in ["LightGBM", "XGBoost", "RandomForest", "MLP", "MLR (paper)"]:
        tag = mod.replace(" (paper)", "Paper")
        macros[f"Rank{tag}"] = f"{ar[mod]:.2f}"
        macros[f"WilP{tag}"] = ("<10^{-4}" if wil.loc[mod, 'p_value'] < 1e-4 else (sci(wil.loc[mod, 'p_value']) if wil.loc[mod, 'p_value'] < 1e-2 else f"{wil.loc[mod, 'p_value']:.3f}"))
        macros[f"WilGain{tag}"] = f"{wil.loc[mod, 'mean_rel_rmse_gain_pct']:.1f}"
        macros[f"Wins{tag}"] = f"{int(wil.loc[mod, 'wins'])}"
    macros["BestRankModel"] = ar.idxmin()

# ---- interpretability
if os.path.exists(f"{T}/interpretability.csv"):
    it = pd.read_csv(f"{T}/interpretability.csv").set_index("dataset")
    rows = [("$\\lambda_{\\mathrm{num}}/n$", "lambda_num_over_n", "sci"), ("$\\lambda_{\\mathrm{cat}}/n$", "lambda_cat_over_n", "sci"),
            ("selected $\\delta$", "delta_selected", "d"), ("Stage-2 loss", "stage2_loss", "s"), ("$\\eta^\\star$", "eta_star", 3),
            ("listings down-weighted ($w_i<1$, \\%)", "frac_downweighted", "pct"), ("IRLS iterations (Stage 1)", "irls_iters", "i"),
            ("IRLS objective monotone", "irls_monotone", "b"), ("implied annual depreciation (\\%)", "annual_depreciation_pct", 1),
            ("mileage elasticity $\\partial\\log P/\\partial\\log(1+\\mathrm{km})$", "km_elasticity", 3),
            ("$R^2_{\\log}$ of backbone alone", "R2log_linear_part", 3), ("$R^2_{\\log}$ of full RGR-RB", "R2log_full", 3),
            ("boosting trees kept", "n_trees", "i")]
    lines = []
    for lab, col, f in rows:
        cells = []
        for k in dsets:
            if col not in it.columns:
                cells.append("--"); continue
            v = it.loc[k, col]
            if f == "sci": c = f"${float(v):.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}$"
            elif f == "d": c = "$\\infty$" if float(v) > 1e5 else f"{float(v):g}"
            elif f == "s": c = "Huber" if str(v) == "huber" else "$\\ell_2$"
            elif f == "pct": c = f"{100*float(v):.1f}"
            elif f == "i": c = f"{int(v)}"
            elif f == "b": c = "yes" if str(v) in ("True", "1") else "no"
            else: c = f"{float(v):.{f}f}"
            cells.append(c)
        lines.append(lab + " & " + " & ".join(cells) + " \\\\")
    w("tab_interp", f"""\\begin{{table}}[t]\\centering\\footnotesize
\\caption{{Fitted RGR-RB (first fold of each dataset): selected hyper-parameters, convergence and the auditable quantities of
the backbone.}}\\label{{tab:interp}}
\\begin{{tabular}}{{@{{}}l{'r'*len(dsets)}@{{}}}}\\toprule
Quantity & {' & '.join(NAMES[k] for k in dsets)}\\\\\\midrule
""" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")
    for k in dsets:
        kk = k.replace("1", "One").replace("2", "Two").replace("3", "Three")
        macros[f"{kk}Dep"] = f"{it.loc[k, 'annual_depreciation_pct']:.1f}"
        macros[f"{kk}KmEl"] = f"{it.loc[k, 'km_elasticity']:.3f}"
        macros[f"{kk}LinShare"] = f"{it.loc[k, 'R2log_linear_part']:.3f}"
        macros[f"{kk}FullShare"] = f"{it.loc[k, 'R2log_full']:.3f}"
        macros[f"{kk}DownW"] = f"{100*it.loc[k, 'frac_downweighted']:.1f}"
        macros[f"{kk}Eta"] = f"{it.loc[k, 'eta_star']:.2f}" if 'eta_star' in it.columns else '--'

# ---- age shift
if os.path.exists(f"{T}/age_shift.csv"):
    sh = pd.read_csv(f"{T}/age_shift.csv")
    pv = sh.pivot(index="model", columns="dataset", values="RMSE_log")
    pr2 = sh.pivot(index="model", columns="dataset", values="R2")
    mods = ["MLR (paper)", "Ridge-log", "Huber-log", "MLP", "RandomForest", "XGBoost", "LightGBM", "RGR", "Ridge-RB", "RGR-RB"]
    lines = []
    for mod in mods:
        if mod not in pv.index: continue
        cells = []
        for k in pv.columns:
            b = pv[k].idxmin() == mod
            v = fmt(pv.loc[mod, k], 4); v = f"\\textbf{{{v}}}" if b else v
            cells += [v, fmt(pr2.loc[mod, k], 3)]
        lines.append(f"{LABEL[mod]} & " + " & ".join(cells) + " \\\\")
    nt = sh.groupby("dataset")[["n_train", "n_test", "age_thr"]].first()
    hdr = " & ".join([f"\\multicolumn{{2}}{{c}}{{{NAMES[k]}}}" for k in pv.columns])
    cm = " ".join([f"\\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(pv.columns))])
    w("tab_shift", f"""\\begin{{table}}[t]\\centering\\footnotesize
\\caption{{Age-shift extrapolation: models are trained on vehicles older than the 15\\% age quantile and tested on the
newest 15\\% (test sizes: {', '.join(f'{NAMES[k]} {int(nt.loc[k,"n_test"]):,}' for k in pv.columns)}).}}\\label{{tab:shift}}
\\begin{{tabular}}{{@{{}}l{'rr'*len(pv.columns)}@{{}}}}\\toprule
 & {hdr}\\\\ {cm}
Model & {' & '.join(['RMSE$_{\\log}$ & $R^2$']*len(pv.columns))}\\\\\\midrule
""" + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")

# ---- theory checks
th = json.load(open(f"{T}/theory_checks.json")) if os.path.exists(f"{T}/theory_checks.json") else None
cond = pd.read_csv(f"{T}/condition_numbers.csv").set_index("dataset")
if th:
    macros.update(dict(ThSigma=f"{th['sigma2']:.4f}", ThMseOls=f"{th['mse_ols']:.4f}", ThLamHK=f"{th['lam_hk_bound']:.3f}",
                       ThLamOpt=f"{th['lam_opt']:.2f}", ThMseOpt=f"{th['mse_opt']:.4f}",
                       ThMcErr=f"{100*th['mc_max_rel_err']:.1f}", ThLoo=sci(th['loo_identity_max_abs_err']),
                       ThGain=f"{100*(1-th['mse_opt']/th['mse_ols']):.1f}"))
for k in cond.index:
    kk = k.replace("1", "One").replace("2", "Two").replace("3", "Three")
    macros[f"{kk}P"] = str(int(cond.loc[k, "p"]))
    macros[f"{kk}KappaReg"] = sci(cond.loc[k, "kappa_at_1e4"])

with open(f"{DST}/numbers.tex", "w") as f:
    f.write("% Auto-generated from notebook outputs by make_tables.py -- do not edit by hand\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(len(macros), "macros;", sorted(os.listdir(f'{DST}/tables')))

os.makedirs(f"{DST}/figures", exist_ok=True)
for f in os.listdir(FIG):
    if f.endswith(".pdf"):
        shutil.copy(f"{FIG}/{f}", f"{DST}/figures/{f}")
shutil.make_archive(f"{OUT}/overleaf_update", "zip", DST)
print("Overleaf update archive:", f"{OUT}/overleaf_update.zip")
# In Colab: from google.colab import files; files.download("outputs/overleaf_update.zip")

# %% [markdown]
# ## 10. All graphs together
# Shows every figure of the paper in one place and also saves them into a single PDF, `outputs/all_figures.pdf`.

# %%
from IPython.display import display, Markdown, Image as IPImage
from matplotlib.backends.backend_pdf import PdfPages
FIG_LIST = [
    ("fig_price_distributions", "Fig. 2 – Price distributions (raw vs log)"),
    ("fig_depreciation_eda", "Fig. 3 – Median log price by vehicle age"),
    ("fig_theory_mse", "Fig. 4a – Exact MSE vs Monte Carlo (Theorems 2–3)"),
    ("fig_theory_stability", "Fig. 4b – Condition number and perturbation bound (Theorem 4)"),
    ("fig_irls_convergence", "Fig. 5 – IRLS monotone convergence (Theorem 6)"),
    ("fig_benchmark_rmse_log", "Fig. 6 – Benchmark: RMSE of log price"),
    ("fig_average_ranks", "Fig. 7 – Average ranks and critical difference"),
    ("fig_outlier_protocols", "Fig. 8 – Outlier protocols A / B / C"),
    ("fig_age_shift", "Age-shift extrapolation (newest 15%)"),
    ("fig_pred_vs_actual", "Fig. 9 – Predicted vs actual prices (RGR-RB)"),
]
with PdfPages(f"{OUT}/all_figures.pdf") as pdf:
    for name, title in FIG_LIST:
        path = f"{FIG}/{name}.png"
        if not os.path.exists(path):
            print("missing:", name); continue
        display(Markdown(f"### {title}"))
        display(IPImage(filename=path, width=900))
        img = plt.imread(path)
        h, w_ = img.shape[:2]
        fig = plt.figure(figsize=(11, 11 * h / w_ + 0.6))
        plt.imshow(img); plt.axis("off"); plt.title(title, fontsize=11, color=INK)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
print("All figures saved together in", f"{OUT}/all_figures.pdf")
# In Colab: from google.colab import files; files.download(f"{OUT}/all_figures.pdf")
