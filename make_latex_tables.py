"""Turn notebook outputs (CSV/JSON) into LaTeX tables + a numbers.tex macro file for the paper."""
import json, sys, os
import numpy as np, pandas as pd

OUT = sys.argv[1]            # outputs dir of the notebook run
DST = sys.argv[2]            # paper dir
T = f"{OUT}/tables"
os.makedirs(f"{DST}/tables", exist_ok=True)
NAMES = {"D1": "CarDekho-301", "D2": "CarDekho-15k", "D3": "Craigslist-US"}
ORDER = ["MLR (paper)", "Ridge (paper)", "OLS-log", "Ridge-log", "Lasso-log", "ElasticNet-log", "Huber-log",
         "KNN", "MLP", "RandomForest", "XGBoost", "LightGBM", "Ridge-GCV", "GR", "RGR", "Ridge-RB", "RGR-RB"]
LABEL = {m: m for m in ORDER}
LABEL.update({"RGR-RB": r"\textbf{RGR-RB (ours)}", "RGR": "RGR (ours, Stage 1)", "GR": "GR (ablation)",
              "Ridge-GCV": "Ridge-GCV (ablation)", "Ridge-RB": "Ridge-RB (ablation)",
              "MLR (paper)": "MLR (raw price)", "Ridge (paper)": "Ridge (raw price)", "KNN": "$k$-NN",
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
C: IQR rule applied to training \emph{and} test folds (common in earlier studies). Mean over folds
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
