"""RGR-RB: Robust Generalized Ridge with Residual Boosting.

Stage 1 (RGR): Huber-loss generalized ridge on log price with separate penalties for numeric and
categorical coefficients, chosen by weighted GCV, solved by IRLS (a monotone MM algorithm).
Stage 2 (RB): LightGBM fitted to Stage-1 residuals, blended with the closed-form weight
eta* = clip(<r, g> / <g, g>, 0, 1) computed on a validation split.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import linalg
import lightgbm as lgb

SEED = 42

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
