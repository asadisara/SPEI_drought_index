# **LEVERAGING INTERPRETABLE MACHINE LEARNING FOR DROUGHT MONITORING IN THE CANARY ISLANDS: A DATA‑DRIVEN STUDY**

A modular Python framework for computing SPEI‑based drought indicators, engineering predictive features, training machine learning models with chronological validation, quantifying prediction uncertainty, and generating interpretable drought forecasts across the Canary Islands. The workflow integrates Random Forest and XGBoost models with SHAP and LIME interpretability tools, producing transparent, data‑driven predictions of short‑term drought conditions.

## Input data
Input datasets can be freely downloaded [here](https://www.miteco.gob.es/ca/agua/temas/evaluacion-de-los-recursos-hidricos/evaluacion-recursos-hidricos-regimen-natural.html).

## How to run
> [!IMPORTANT]  
> This code is shared for transparency and does not run out‑of‑the‑box, as the training CSV files are not included in this repository.

First, make sure you have conda installed. Then install the environment and dependencies.

## 1. Clone the project:

```bash
git clone [https://github.com/asadisara/SPEI_drought_index.git](https://github.com/asadisara/SPEI_drought_index.git)
```

## 2. Create and activate the environment

```bash
cd SPEI_drought_index
conda create -n spei-env python=3.11
conda activate spei-env
pip install -r requirements.txt
```

## 3. Add your data (and optionally compute SPEI first)

```bash
data/
    Date_tenerife_spei3.csv
```

This repository does not include datasets, so the code will not run until you add your own CSV files. If you start from monthly precipitation and PET (`date`, `precip`, `pet`), you can first run `python spei_calculation.py` to compute `SPEI-3` and `SPEI-6` using the Log-Logistic (Fisk) distribution (following the R `SPEI` v1.8.1 methodology), then format the selected scale as `Date` and `Average` for `main.py`.

## 4. Run the full modelling pipeline

```bash
python main.py
```

This executes:

- feature engineering (lagged SPEI values, shifted rolling statistics, and cyclic month encodings) and temporal splitting (historical train/test vs. recent out-of-time validation) <br />

- model training, time-series cross-validation, hyperparameter search, and sensitivity analysis <br />

- baseline benchmarking (persistence, linear autoregressive, and seasonal climatology) <br />

- evaluation across splits (`MSE`, `RMSE`, `MAE`, `R²`, `NSE`, `KGE`, `PBIAS`), regime-specific error analysis, and 5-category drought classification <br />

- uncertainty quantification (80% prediction intervals via Random Forest tree percentiles and XGBoost quantile regression) <br />

- extrema and midpoint detection <br />

- global and local SHAP + LIME interpretability <br />

- figure and table generation (additional multi-island figure scripts are provided in `figures/`) <br />

All outputs will be saved automatically to:

```bash
output/plots/
output/tables/
output/explanations/
```

## 5. (Optional) Clean outputs
If you want to clear previous results:

```bash
rm -rf output/*
```
