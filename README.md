# Retail Demand Forecasting with XGBoost

![Python](https://img.shields.io/badge/python-3.10+-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-orange)
![Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626)

> Daily sales prediction across 10 stores × 50 items × 5 years, with leakage-safe time-series feature engineering and time-aware evaluation.

---

## Overview

This project forecasts daily unit sales for 500 store-item combinations using 5 years of historical data (2013–2017) from the Kaggle Store-Item Demand Forecasting Challenge. The pipeline emphasizes correct time-series methodology — strictly past-only features, a time-aware train/validation split, and honest evaluation that mirrors real deployment.

The deliberate choice to use a time-aware split (rather than a random one) is central to the project's design. Random splits on time-series data inflate validation accuracy by letting the model "see" nearby future dates during training. This work reports the harder, more honest number you'd actually get when forecasting forward in time.

---

## Results at a Glance

| Metric | Value |
|---|---|
| **Validation MAE** | 6.07 units |
| **Validation R²** | 0.929 |
| **Training data** | 2013–2016 (711,880 rows) |
| **Validation data** | 2017 (179,615 rows) — strictly held-out |
| **Features engineered** | 18 (from 4 raw columns) |

The final model explains ~93% of variance in 2017 daily sales while being trained only on 2013–2016 — a strict held-out future test that mirrors real deployment conditions.

---

## Dataset

[Kaggle Store-Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only)

| Property | Value |
|---|---|
| Rows | 913,000 |
| Date range | 2013-01-01 to 2017-12-31 |
| Stores | 10 |
| Items | 50 |
| Raw columns | `date`, `store`, `item`, `sales` |
| Missing values | None |

Each row is one (store, item, date) combination with units sold.

The dataset is anonymized — no item names, prices, or external context. **For the holiday flag, US holidays were assumed** (the data patterns match US retail seasonality). This assumption is documented and easily swappable via a single line of configuration.

---

## Methodology

### Feature Engineering (18 features from 4 raw columns)

**Calendar features (9):**
- Date decomposition: `month`, `day`
- Cyclical encoding: `m_sin = sin(month · 2π/12)`, `m_cos = cos(month · 2π/12)` — preserves the December→January adjacency that integer encoding loses
- `weekday` (0–6) and binary `weekend` flag
- US holiday flag `is_holiday`
- `store`, `item` (entity IDs)

**Time-aware features (9):**
- Lag features: `lag_1`, `lag_7`, `lag_14`, `lag_30` — same-store-item sales N days ago
- Rolling means: `rolling_mean_3`, `rolling_mean_7`, `rolling_mean_14` over the last N days *excluding today*
- Rolling stds: `rolling_std_7`, `rolling_std_14`

**Critical: leakage prevention**

Rolling features use `.shift(1).rolling(N)` rather than `.rolling(N)` — without the shift, today's rolling mean would include today's sales (the target), creating data leakage. All lag and rolling features were computed *per (store, item)* via `groupby`, ensuring each series's history doesn't contaminate another's.

### Time-Aware Train/Validation Split

| Split | Years | Rows | Rationale |
|---|---|---|---|
| Train | 2013–2016 | 711,880 | All available historical data |
| Val | 2017 | 179,615 | Strictly held-out future year |

Random splits would let the model see future dates during training, inflating accuracy. Time-aware splits mirror real deployment, where you predict forward from past data only.

The `year` feature was dropped because it cannot generalize beyond training years — including it would either become a "this is val" leak or fail at deployment when the production year (2018+) is outside the training range.

### Model Comparison

All five models were trained on the same 18 features, with `StandardScaler` fit only on training data.

| Model | Train MAE | Val MAE | Val R² |
|---|---|---|---|
| LinearRegression | 6.339 | 6.788 | — |
| Ridge | 6.339 | 6.788 | — |
| Lasso | 6.462 | 6.939 | — |
| XGBoost (default, 100 trees) | 5.604 | 6.070 | — |
| XGBoost (RandomSearchCV-tuned) | 5.618 | 6.056 | — |
| **XGBoost (final, 500 trees, depth 10)** | **5.022** | **6.066** | **0.929** |

Best hyperparameters from RandomizedSearchCV (20 iterations × 3-fold CV):

```python
{
  'subsample':       0.8,
  'n_estimators':    200,
  'max_depth':       7,
  'learning_rate':   0.05,
  'gamma':           5,
  'colsample_bytree': 0.9,
}
```

---

## Key Findings

**1. Feature engineering carried more of the signal than model choice.**

With identical strong features (lag and rolling), linear regression achieved Val MAE 6.79 — only ~12% worse than tuned XGBoost (6.06). This contradicts the common narrative that "complex models always win" — when time-series features are well-designed, the marginal gain from non-linear models is modest. The biggest predictive lever was feature design, not model selection.

**2. Validation MAE plateaued around 6.07 regardless of model capacity.**

Default XGBoost (100 trees, depth 6) and extended capacity (500 trees, depth 10) achieved nearly identical val MAE despite vastly different training MAE (5.60 vs 5.02). Extra capacity overfit training data without improving generalization — a clear signal we'd hit the feature-set ceiling.

**3. Time-aware vs random split is a methodologically critical choice for time series.**

Inside the hyperparameter-tuning CV (random K-folds within the training set), the model's MAE was ~5.71 — noticeably better than the 6.07 measured on the strictly held-out 2017 val set. That gap is the price of going from "interpolation between known dates" to "extrapolation into a future year." Reporting only the random-CV number would overstate deployment performance.

**4. Feature importance confirmed the autocorrelation hypothesis.**

The top 3 features (`rolling_mean_7`, `rolling_mean_14`, `lag_7`) account for ~80% of total importance. Calendar features add ~12%. The holiday flag and store/item IDs are near-zero — the latter because lag/rolling features (computed per-entity) already encode store-item-specific behavior.

**5. Diagnostic plots revealed two opportunities for further work.**

- **Slight under-prediction bias** (mean residual 0.32 units) — tree models can't extrapolate beyond training-range values, and 2017 had higher overall sales due to growth trend.
- **Heteroscedasticity** (residual variance grows with predicted level) — typical of count data. Log-transforming the target would likely stabilize variance and improve performance on high-volume items.

---

## Diagnostic Visualizations

### Exploratory Data Analysis
![EDA plots](results/eda_plots.png)

Distribution of daily sales (right-skewed), 5-year trend with yearly seasonality, weekly cycle (Sunday peak), and monthly seasonality (July peak).

### Feature Importance
![Feature importance](results/feature_importance.png)

Top 3 features account for ~80% of total importance. Calendar features add ~12%. Holiday flag and entity IDs are nearly zero.

### Model Diagnostics
![Diagnostic plots](results/diagnostic.png)

Predicted vs actual (tight cloud around 45° line), residual distribution (symmetric, mean 0.32), one store-item over 2017 (model tracks actuals closely), residuals vs predicted (mild heteroscedasticity funnel).

---

## Repository Structure

```
retail-demand-forecasting/
├── README.md                       # This file
├── requirements.txt                # Python dependencies
├── .gitignore
├── notebooks/
│   └── demand_forecasting.ipynb    # End-to-end pipeline
├── results/
│   ├── eda_plots.png
│   ├── feature_importance.png
│   └── diagnostic.png
└── data/
    └── README.md                   # Kaggle download instructions
```

---

## Setup and Reproduction

### Requirements

- Python 3.10+
- See `requirements.txt` for package versions

### Steps

1. Clone the repo:
   ```bash
   git clone https://github.com/nitish-reddy25/retail-demand-forecasting.git
   cd retail-demand-forecasting
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download the dataset (see `data/README.md` for Kaggle setup) and place `train.csv` in the `data/` directory.

4. Open `notebooks/demand_forecasting.ipynb` in Jupyter or Colab and run all cells top-to-bottom.

The notebook is self-contained — feature engineering, model training, hyperparameter tuning, and evaluation all run from `train.csv`.

---

## Future Improvements

- **Log-transform the target** — likely fixes the heteroscedasticity observed in residual plots
- **Year-over-year growth feature** — addresses the slight under-prediction bias from tree extrapolation limits
- **`TimeSeriesSplit` for hyperparameter tuning** — current setup uses 3-fold random CV; time-aware folds would be more methodologically rigorous
- **External data integration** — price, promotion, and weather features (where available in production) would likely improve performance well beyond what's achievable from sales history alone
- **Hierarchical or per-entity models** — exploring whether item-specific or store-specific models outperform a single global model on a per-segment basis

---

## References

- **Dataset:** [Kaggle Store-Item Demand Forecasting Challenge](https://www.kaggle.com/competitions/demand-forecasting-kernels-only)
- **XGBoost:** Chen, T., & Guestrin, C. (2016). [*XGBoost: A Scalable Tree Boosting System*](https://arxiv.org/abs/1603.02754). KDD '16.
- **Random vs grid search:** Bergstra, J., & Bengio, Y. (2012). [*Random Search for Hyper-Parameter Optimization*](https://www.jmlr.org/papers/v13/bergstra12a.html). Journal of Machine Learning Research, 13.

---

**Author:** Nitish Kumar Reddy — [@nitish-reddy25](https://github.com/nitish-reddy25)
