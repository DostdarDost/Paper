# RGR-RB: A Robust and Interpretable Hybrid Estimator for Used-Car Price Prediction

Code, data pipeline and results for the paper

> T. Saleem, M. ur Rehman, D. Ali and S. M. Audu, *RGR-RB: A Robust and Interpretable Hybrid Estimator for
> Used-Car Price Prediction* (manuscript, 2026).

RGR-RB is a two-stage estimator for the logarithm of the price of a used car.

1. **Stage 1 – Robust Generalized Ridge (RGR).** A linear model with a Huber loss and two ridge penalties, one for
   numeric and one for categorical (dummy) coefficients. The penalties are chosen in closed form by weighted
   generalized cross-validation, the robustness level δ ∈ {1.345, 2, 3, ∞} is chosen on a validation split, and the
   model is fitted by iteratively reweighted least squares (a monotone majorize–minimize algorithm).
2. **Stage 2 – Residual Boosting (RB).** LightGBM is fitted to the Stage-1 residuals with early stopping and added
   with the closed-form weight η* = clip(⟨r, g⟩ / ‖g‖², 0, 1).

The prediction is `x'β + η* g(x)`: the linear part gives depreciation rates, mileage elasticities and brand premiums
directly, and the boosted part is a weighted correction.

## Repository layout

```
rgrrb/                      Python package
  estimator.py              Design matrix, RGR (Stage 1) and RGRRB (full model)
  data.py                   download + preprocessing of the three data sets
examples/quickstart.py      fit RGR-RB on one split and print results (about 1 minute)
scripts/run_experiments.py  full pipeline of the paper: theory checks, 17-model benchmark,
                            statistical tests, outlier protocols, age shift, figures
scripts/make_latex_tables.py  turn results into LaTeX tables and numbers.tex
notebooks/
  RGR_RB_car_price.ipynb               Google Colab notebook (GPU, Drive checkpoints, resume)
  RGR_RB_paper_run_with_outputs.ipynb  the executed run that produced the paper's results
results/tables, results/figures        results reported in the paper
```

## Installation

```bash
git clone https://github.com/<your-username>/RGR-RB.git
cd RGR-RB
pip install -r requirements.txt
```

Python 3.9 or newer is required.

## Usage

Quick start (downloads the data automatically):

```bash
python examples/quickstart.py --dataset D2     # D1 = CarDekho-301, D2 = CarDekho-15k, D3 = Craigslist-US
```

Use the estimator in your own code:

```python
import numpy as np
from rgrrb import load, Design, RGR

d = load("D2")                                    # preprocessed CarDekho-15k
des = Design().fit(d["num_lin"], d["cat"])
X = des.transform(d["num_lin"], d["cat"])
rgr = RGR(groups=True, huber=True).fit(X, np.log(d["price"]), des.groups)
print(rgr.lam_[:3], rgr.c_)                       # selected penalties and Huber threshold
```

See `examples/quickstart.py` for the full two-stage model (`RGRRB`), which also needs tree features and a
validation split.

Reproduce every table and figure of the paper:

```bash
python scripts/run_experiments.py                 # about 50–60 min on 2 CPU cores
QUICK=1 python scripts/run_experiments.py         # smoke test on a subsample, about 8 min
python scripts/make_latex_tables.py outputs outputs/latex
```

On Google Colab, open `notebooks/RGR_RB_car_price.ipynb`, choose **Runtime → Change runtime type → T4 GPU** and
**Run all**. Results are saved to Google Drive after every fold, so a disconnected run continues where it stopped.

## Data

All three data sets are public and are downloaded by the code from GitHub mirrors of the Kaggle originals.

| Key | Data set | Market | Raw listings | Used after cleaning |
|---|---|---|---:|---:|
| D1 | [Vehicle dataset from CarDekho](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho) | India | 301 | 301 |
| D2 | [CarDekho used car data](https://www.kaggle.com/datasets/manishkr1754/cardekho-used-car-data) | India | 15,411 | 15,242 |
| D3 | [Used cars dataset (Craigslist)](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data) | USA | 426,880 | 245,593 |

Cleaning removes only invalid records (impossible prices, years or odometer readings, missing key fields, exact
duplicates). Statistical outlier removal is not applied; its effect is studied separately in the paper.

## Main results

Mean over cross-validation folds (25, 5 and 3 folds), no outlier removal. Each cell is R² on the price scale /
RMSE of log price.

| Model | CarDekho-301 | CarDekho-15k | Craigslist-US |
|---|---|---|---|
| MLR (raw price) | 0.861 / 1.7213 | 0.664 / 2.0466 | 0.527 / 1.7509 |
| Ridge (log price) | 0.967 / 0.1642 | 0.849 / 0.1848 | 0.730 / 0.4784 |
| Random forest | 0.870 / 0.2202 | 0.885 / 0.1742 | 0.796 / 0.4270 |
| XGBoost | 0.874 / 0.2243 | 0.891 / 0.1621 | 0.856 / 0.3731 |
| LightGBM | 0.886 / 0.2130 | 0.896 / 0.1632 | 0.850 / 0.3730 |
| MLP | 0.884 / 0.2409 | 0.913 / 0.1645 | 0.840 / 0.3858 |
| RGR (Stage 1 only) | 0.970 / 0.1632 | 0.843 / 0.1849 | 0.727 / 0.4845 |
| **RGR-RB** | **0.968 / 0.1641** | **0.889 / 0.1639** | **0.849 / 0.3734** |

RGR-RB is much more accurate than tree ensembles on small data and as accurate as XGBoost and LightGBM on large data,
and it has the best balanced average rank among the 17 models (Friedman test, p ≈ 1.7 × 10⁻³⁶). Full results are in
`results/tables/`.

## Citation

```bibtex
@unpublished{saleem2026rgrrb,
  author = {Saleem, Tayyeba and ur Rehman, Maaz and Ali, Dostdar and Audu, Shuaibu Muhammad},
  title  = {{RGR-RB}: A Robust and Interpretable Hybrid Estimator for Used-Car Price Prediction},
  note   = {Manuscript},
  year   = {2026}
}
```

## License

MIT License (see `LICENSE`). The data sets keep the licenses of their original sources on Kaggle.
