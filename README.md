# SPEI_drought_index — Revised Repository Files

## `feature_engineering.py`

```python
import numpy as np
import pandas as pd


def create_features(df, lags=12):
    """Create lagged SPEI features, lagged rolling statistics, and cyclic month encodings."""
    df = df.copy()

    for i in range(1, lags + 1):
        df[f"lag_{i}"] = df["Average"].shift(i)

    # Shift before rolling so current-step target values are never included in features
    shifted_avg = df["Average"].shift(1)
    df["rolling_mean_3"] = shifted_avg.rolling(window=3).mean()
    df["rolling_std_3"] = shifted_avg.rolling(window=3).std()

    # Cyclic encoding preserves circular continuity between December (12) and January (1)
    df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12)
    df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12)

    df.dropna(inplace=True)
    return df


def split_temporal_data(df, cutoff_date="2018-09-01", train_ratio=0.8, verbose=True):
    """Split feature-engineered data into historical train/test and recent out-of-time validation sets."""
    cutoff_ts = pd.to_datetime(cutoff_date)

    historical_data = df[df.index <= cutoff_ts]
    recent_data = df[df.index > cutoff_ts]

    X_hist = historical_data.drop("Average", axis=1)
    y_hist = historical_data["Average"]

    split_index = int(len(X_hist) * train_ratio)
    X_train, X_test_hist = X_hist.iloc[:split_index], X_hist.iloc[split_index:]
    y_train, y_test_hist = y_hist.iloc[:split_index], y_hist.iloc[split_index:]

    X_recent = recent_data.drop("Average", axis=1)
    y_recent = recent_data["Average"]

    if verbose:
        print("=" * 50)
        print("TEMPORAL DATA SPLIT SUMMARY")
        print("=" * 50)
        if len(X_train) > 0:
            print(
                f"Training Period (Historical): "
                f"{X_train.index[0].strftime('%Y-%m-%d')} to {X_train.index[-1].strftime('%Y-%m-%d')} "
                f"({len(X_train)} obs)"
            )
        if len(X_test_hist) > 0:
            print(
                f"Internal Test Period (Historical): "
                f"{X_test_hist.index[0].strftime('%Y-%m-%d')} to {X_test_hist.index[-1].strftime('%Y-%m-%d')} "
                f"({len(X_test_hist)} obs)"
            )
        if len(X_recent) > 0:
            print(
                f"Recent Validation Period (After {cutoff_ts.strftime('%Y-%m-%d')}): "
                f"{X_recent.index[0].strftime('%Y-%m-%d')} to {X_recent.index[-1].strftime('%Y-%m-%d')} "
                f"({len(X_recent)} obs)"
            )
        else:
            print(f"Recent Validation Period (After {cutoff_ts.strftime('%Y-%m-%d')}): 0 obs")
        print(f"Total Historical Observations (after feature lag drop): {len(y_hist)}")
        print("=" * 50)

    return {
        "historical_data": historical_data,
        "recent_data": recent_data,
        "X_hist": X_hist,
        "y_hist": y_hist,
        "X_train": X_train,
        "y_train": y_train,
        "X_test_hist": X_test_hist,
        "y_test_hist": y_test_hist,
        "X_recent": X_recent,
        "y_recent": y_recent,
    }
```

## `model_training.py`

```python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, learning_curve
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


def get_timeseries_cv(n_splits=5):
    """Create a chronological TimeSeriesSplit cross-validator."""
    return TimeSeriesSplit(n_splits=n_splits)


def build_pipelines():
    """Build Random Forest and XGBoost regressor pipelines."""
    rf_pipeline = Pipeline([
        ("rf", RandomForestRegressor(random_state=42))
    ])

    xgb_pipeline = Pipeline([
        ("xgb", XGBRegressor(random_state=42))
    ])

    return rf_pipeline, xgb_pipeline


def get_param_grids():
    """Return hyperparameter search spaces for Random Forest and XGBoost."""
    rf_param_grid = {
        "rf__n_estimators": [100, 200, 300],
        "rf__max_depth": [10, 20, 30, None],
        "rf__min_samples_split": [2, 5, 10],
        "rf__min_samples_leaf": [1, 2, 4],
    }

    xgb_param_grid = {
        "xgb__n_estimators": [100, 200, 300],
        "xgb__max_depth": [3, 5, 7],
        "xgb__learning_rate": [0.01, 0.1, 0.3],
        "xgb__subsample": [0.8, 0.9, 1.0],
    }

    return rf_param_grid, xgb_param_grid


def train_models(
    X_train,
    y_train,
    rf_pipeline,
    xgb_pipeline,
    rf_param_grid,
    xgb_param_grid,
    cv=None,
    n_iter=20,
):
    """Run time-series cross-validated RandomizedSearchCV for RF and XGBoost."""
    if cv is None:
        cv = get_timeseries_cv(n_splits=5)

    rf_random = RandomizedSearchCV(
        rf_pipeline,
        rf_param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        random_state=42,
        return_train_score=True,
    )

    xgb_random = RandomizedSearchCV(
        xgb_pipeline,
        xgb_param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring="neg_mean_squared_error",
        n_jobs=-1,
        random_state=42,
        return_train_score=True,
    )

    rf_random.fit(X_train, y_train)
    xgb_random.fit(X_train, y_train)

    return rf_random, xgb_random


def analyze_hyperparameter_sensitivity(searches, top_n=5):
    """Print top hyperparameter configurations and RMSE spread across top candidates."""
    print("\n" + "=" * 50)
    print("HYPERPARAMETER SEARCH SPACE SENSITIVITY ANALYSIS")
    print("=" * 50)

    sensitivity_summary = {}

    for name, rand_search in searches.items():
        cv_res_df = pd.DataFrame(rand_search.cv_results_).copy()
        cv_res_df["mean_test_rmse"] = np.sqrt(-cv_res_df["mean_test_score"])
        cv_res_df = cv_res_df.sort_values(by="mean_test_rmse", ascending=True)

        top_configs = cv_res_df.head(top_n).reset_index(drop=True)

        print(f"\n{name} - Top {top_n} Hyperparameter Configurations & Sensitivity:")
        for idx, row in top_configs.iterrows():
            print(f"  Rank {idx + 1}: RMSE = {row['mean_test_rmse']:.4f} | Params: {row['params']}")

        best_rmse = float(top_configs["mean_test_rmse"].iloc[0])
        worst_top_rmse = float(top_configs["mean_test_rmse"].iloc[-1])
        pct_variation = ((worst_top_rmse - best_rmse) / best_rmse) * 100 if best_rmse > 0 else 0.0

        sensitivity_summary[name] = {
            "top_configs": top_configs,
            "best_rmse": best_rmse,
            "worst_top_rmse": worst_top_rmse,
            "pct_variation": pct_variation,
        }

        print(f"  -> Variation across top {top_n} configurations: {pct_variation:.2f}%")

    print("=" * 50)
    return sensitivity_summary


def plot_xgboost_learning_curve(xgb_best_params, X_train, y_train, cv, output_path, show_plot=False):
    """Plot and save dual-axis training vs. validation MSE learning curve for XGBoost."""
    cleaned_params = {
        k.replace("xgb__", ""): v for k, v in xgb_best_params.items()
    }
    xgb_best_model = XGBRegressor(**cleaned_params, random_state=42)

    train_sizes, train_scores, test_scores = learning_curve(
        xgb_best_model,
        X_train,
        y_train,
        cv=cv,
        scoring="neg_mean_squared_error",
        train_sizes=np.linspace(0.1, 1.0, 10),
        n_jobs=-1,
    )

    train_mse = -np.mean(train_scores, axis=1)
    test_mse = -np.mean(test_scores, axis=1)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(
        train_sizes / len(X_train) * 100,
        train_mse,
        label="Train MSE",
        marker="o",
        color="blue",
    )
    ax1.set_xlabel("Training Set Size (%)")
    ax1.set_ylabel("Train MSE", color="blue")
    ax1.tick_params(axis="y", labelcolor="blue")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(
        train_sizes / len(X_train) * 100,
        test_mse,
        label="Test MSE",
        marker="s",
        color="orange",
    )
    ax2.set_ylabel("Test MSE", color="orange")
    ax2.tick_params(axis="y", labelcolor="orange")

    plt.title("Learning Curve: XGBoost (Train vs Test MSE)")
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    if show_plot:
        plt.show()
    plt.close(fig)


def compute_prediction_intervals(rf_model, xgb_best_params, X_train, y_train, X_eval, y_eval):
    """Compute 80% prediction intervals (10th-90th percentiles) for RF and quantile XGBoost."""
    rf_estimator_fitted = rf_model.named_steps["rf"]
    tree_preds = np.array([tree.predict(X_eval) for tree in rf_estimator_fitted.estimators_]).T

    rf_lower = np.percentile(tree_preds, 10, axis=1)
    rf_median = np.percentile(tree_preds, 50, axis=1)
    rf_upper = np.percentile(tree_preds, 90, axis=1)

    cleaned_params = {
        k.replace("xgb__", ""): v for k, v in xgb_best_params.items()
    }
    xgb_lower_model = XGBRegressor(
        **cleaned_params, objective="reg:quantileerror", quantile_alpha=0.1, random_state=42
    )
    xgb_median_model = XGBRegressor(
        **cleaned_params, objective="reg:quantileerror", quantile_alpha=0.5, random_state=42
    )
    xgb_upper_model = XGBRegressor(
        **cleaned_params, objective="reg:quantileerror", quantile_alpha=0.9, random_state=42
    )

    xgb_lower_model.fit(X_train, y_train)
    xgb_median_model.fit(X_train, y_train)
    xgb_upper_model.fit(X_train, y_train)

    xgb_lower = xgb_lower_model.predict(X_eval)
    xgb_median = xgb_median_model.predict(X_eval)
    xgb_upper = xgb_upper_model.predict(X_eval)

    y_true = np.asarray(y_eval)
    rf_coverage = float(np.mean((y_true >= rf_lower) & (y_true <= rf_upper)) * 100)
    rf_width = float(np.mean(rf_upper - rf_lower))

    xgb_coverage = float(np.mean((y_true >= xgb_lower) & (y_true <= xgb_upper)) * 100)
    xgb_width = float(np.mean(xgb_upper - xgb_lower))

    print("\n" + "=" * 50)
    print("UNCERTAINTY QUANTIFICATION: 80% PREDICTION INTERVALS")
    print("=" * 50)
    print(f"RF  80% PI Coverage: {rf_coverage:.2f}% | Mean Interval Width: {rf_width:.3f}")
    print(f"XGB 80% PI Coverage: {xgb_coverage:.2f}% | Mean Interval Width: {xgb_width:.3f}")
    print("=" * 50)

    return {
        "rf": {
            "lower": rf_lower,
            "median": rf_median,
            "upper": rf_upper,
            "coverage": rf_coverage,
            "width": rf_width,
        },
        "xgb": {
            "lower": xgb_lower,
            "median": xgb_median,
            "upper": xgb_upper,
            "coverage": xgb_coverage,
            "width": xgb_width,
        },
    }


def plot_prediction_intervals(index, y_true, intervals, spei_label, output_path, show_plot=False):
    """Plot and save 80% prediction interval bands for Random Forest and XGBoost."""
    rf_info = intervals["rf"]
    xgb_info = intervals["xgb"]

    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(index, y_true, label=f"Actual {spei_label}", color="black", linewidth=1.5)
    axes[0].plot(index, rf_info["median"], label="RF Median Prediction", color="red", linestyle="-")
    axes[0].fill_between(
        index,
        rf_info["lower"],
        rf_info["upper"],
        color="red",
        alpha=0.2,
        label=f"RF 80% Prediction Interval (Coverage: {rf_info['coverage']:.1f}%)",
    )
    axes[0].set_title("Random Forest: 80% Prediction Intervals (10th - 90th Percentiles)")
    axes[0].set_ylabel(spei_label)
    axes[0].legend(loc="upper left")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    axes[1].plot(index, y_true, label=f"Actual {spei_label}", color="black", linewidth=1.5)
    axes[1].plot(index, xgb_info["median"], label="XGBoost Median Prediction", color="blue", linestyle="-")
    axes[1].fill_between(
        index,
        xgb_info["lower"],
        xgb_info["upper"],
        color="blue",
        alpha=0.2,
        label=f"XGBoost 80% Prediction Interval (Coverage: {xgb_info['coverage']:.1f}%)",
    )
    axes[1].set_title("XGBoost: 80% Prediction Intervals (10th - 90th Percentiles)")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel(spei_label)
    axes[1].legend(loc="upper left")
    axes[1].grid(True, linestyle=":", alpha=0.6)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    if show_plot:
        plt.show()
    plt.close(fig)
```

## `evaluation.py`

```python
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    make_scorer,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_validate


def nse(obs, sim):
    obs = np.asarray(obs)
    sim = np.asarray(sim)
    denom = np.sum((obs - np.mean(obs)) ** 2)
    if denom == 0:
        return np.nan
    return 1 - np.sum((obs - sim) ** 2) / denom


def pbias(obs, sim):
    obs = np.asarray(obs)
    sim = np.asarray(sim)
    denom = np.sum(obs)
    if denom == 0:
        return np.nan
    return 100 * np.sum(sim - obs) / denom


def kge(obs, sim):
    obs = np.asarray(obs)
    sim = np.asarray(sim)
    if np.std(obs) == 0 or np.std(sim) == 0 or np.mean(obs) == 0:
        return np.nan
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def evaluate_predictions(y_true, y_pred):
    """Compute regression and hydrological metrics for observed vs. predicted arrays."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "NSE": float(nse(y_true, y_pred)),
        "KGE": float(kge(y_true, y_pred)),
        "PBIAS": float(pbias(y_true, y_pred)),
    }


def evaluate_model(model, X, y):
    """Predict with a fitted model/search object and compute evaluation metrics."""
    y_pred = model.predict(X)
    return evaluate_predictions(y, y_pred)


def evaluate_timeseries_cv(models, X_train, y_train, cv):
    """Evaluate fitted estimators across time-series CV folds and print Mean ± Std."""
    scorers = {
        "MSE": "neg_mean_squared_error",
        "R2": "r2",
        "MAE": "neg_mean_absolute_error",
        "NSE": make_scorer(nse, greater_is_better=True),
        "KGE": make_scorer(kge, greater_is_better=True),
        "PBIAS": make_scorer(pbias, greater_is_better=False),
    }

    print("\n" + "=" * 50)
    print("RIGOROUS CROSS-VALIDATION PERFORMANCE")
    print("=" * 50)

    cv_metrics_report = {}

    for name, model in models.items():
        cv_results = cross_validate(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring=scorers,
            return_train_score=False,
            n_jobs=-1,
        )

        cv_mse = -cv_results["test_MSE"]
        cv_rmse = np.sqrt(cv_mse)
        cv_r2 = cv_results["test_R2"]
        cv_mae = -cv_results["test_MAE"]
        cv_nse = cv_results["test_NSE"]
        cv_kge = cv_results["test_KGE"]
        cv_pbias = cv_results["test_PBIAS"]

        cv_metrics_report[name] = {
            "Fold_MSEs": cv_mse,
            "MSE_mean": float(np.mean(cv_mse)),
            "MSE_std": float(np.std(cv_mse)),
            "Fold_RMSEs": cv_rmse,
            "RMSE_mean": float(np.mean(cv_rmse)),
            "RMSE_std": float(np.std(cv_rmse)),
            "Fold_R2s": cv_r2,
            "R2_mean": float(np.mean(cv_r2)),
            "R2_std": float(np.std(cv_r2)),
            "Fold_MAEs": cv_mae,
            "MAE_mean": float(np.mean(cv_mae)),
            "MAE_std": float(np.std(cv_mae)),
            "Fold_NSEs": cv_nse,
            "NSE_mean": float(np.mean(cv_nse)),
            "NSE_std": float(np.std(cv_nse)),
            "Fold_KGEs": cv_kge,
            "KGE_mean": float(np.mean(cv_kge)),
            "KGE_std": float(np.std(cv_kge)),
            "Fold_PBIASs": cv_pbias,
            "PBIAS_mean": float(np.mean(cv_pbias)),
            "PBIAS_std": float(np.std(cv_pbias)),
        }

        print(f"\n{name} - Time-Series Cross-Validation Results:")
        print(f"  • MSE   folds: {[f'{v:.4f}' for v in cv_mse]} | Mean ± Std: {np.mean(cv_mse):.4f} ± {np.std(cv_mse):.4f}")
        print(f"  • RMSE  folds: {[f'{v:.4f}' for v in cv_rmse]} | Mean ± Std: {np.mean(cv_rmse):.4f} ± {np.std(cv_rmse):.4f}")
        print(f"  • R²    folds: {[f'{v:.4f}' for v in cv_r2]} | Mean ± Std: {np.mean(cv_r2):.4f} ± {np.std(cv_r2):.4f}")
        print(f"  • MAE   folds: {[f'{v:.4f}' for v in cv_mae]} | Mean ± Std: {np.mean(cv_mae):.4f} ± {np.std(cv_mae):.4f}")
        print(f"  • NSE   folds: {[f'{v:.4f}' for v in cv_nse]} | Mean ± Std: {np.mean(cv_nse):.4f} ± {np.std(cv_nse):.4f}")
        print(f"  • KGE   folds: {[f'{v:.4f}' for v in cv_kge]} | Mean ± Std: {np.mean(cv_kge):.4f} ± {np.std(cv_kge):.4f}")
        print(f"  • PBIAS folds: {[f'{v:.2f}%' for v in cv_pbias]} | Mean ± Std: {np.mean(cv_pbias):.2f}% ± {np.std(cv_pbias):.2f}%")

    print("=" * 50)
    return cv_metrics_report


def evaluate_baselines(X_train, y_train, X_test, y_test, X_recent=None, y_recent=None):
    """Evaluate persistence, linear AR, and seasonal climatology baselines across splits."""
    print("\n" + "=" * 50)
    print("EVALUATING BASELINE / BENCHMARK MODELS")
    print("=" * 50)

    has_recent = X_recent is not None and y_recent is not None and len(X_recent) > 0

    # 1. Persistence baseline (SPEI_t = SPEI_{t-1})
    y_pred_pers_tr = X_train["lag_1"]
    y_pred_pers_te = X_test["lag_1"]
    y_pred_pers_rec = X_recent["lag_1"] if has_recent else None

    # 2. Linear Autoregressive (AR) baseline
    ar_model = LinearRegression()
    ar_model.fit(X_train, y_train)
    y_pred_ar_tr = ar_model.predict(X_train)
    y_pred_ar_te = ar_model.predict(X_test)
    y_pred_ar_rec = ar_model.predict(X_recent) if has_recent else None

    # 3. Seasonal climatology baseline (monthly means fitted on training set)
    train_monthly_means = y_train.groupby(X_train.index.month).mean()
    y_pred_clim_tr = pd.Series(X_train.index.month, index=X_train.index).map(train_monthly_means)
    y_pred_clim_te = pd.Series(X_test.index.month, index=X_test.index).map(train_monthly_means)
    y_pred_clim_rec = (
        pd.Series(X_recent.index.month, index=X_recent.index).map(train_monthly_means)
        if has_recent
        else None
    )

    baselines = {
        "Persistence (SPEI_t = SPEI_t-1)": (y_pred_pers_tr, y_pred_pers_te, y_pred_pers_rec),
        "Linear Autoregressive (AR)": (y_pred_ar_tr, y_pred_ar_te, y_pred_ar_rec),
        "Seasonal Climatology": (y_pred_clim_tr, y_pred_clim_te, y_pred_clim_rec),
    }

    baseline_results = {}

    for name, (y_tr_pred, y_te_pred, y_rec_pred) in baselines.items():
        tr_m = evaluate_predictions(y_train, y_tr_pred)
        te_m = evaluate_predictions(y_test, y_te_pred)

        entry = {
            "Train": tr_m,
            "Test": te_m,
        }

        print(f"\nBaseline Model: {name}")
        print(
            f"  [TRAIN]  RMSE: {tr_m['RMSE']:.4f} | MAE: {tr_m['MAE']:.4f} | "
            f"R²: {tr_m['R2']:.4f} | NSE: {tr_m['NSE']:.4f} | KGE: {tr_m['KGE']:.4f} | "
            f"PBIAS: {tr_m['PBIAS']:.2f}%"
        )
        print(
            f"  [TEST]   RMSE: {te_m['RMSE']:.4f} | MAE: {te_m['MAE']:.4f} | "
            f"R²: {te_m['R2']:.4f} | NSE: {te_m['NSE']:.4f} | KGE: {te_m['KGE']:.4f} | "
            f"PBIAS: {te_m['PBIAS']:.2f}%"
        )

        if has_recent:
            rec_m = evaluate_predictions(y_recent, y_rec_pred)
            entry["Recent"] = rec_m
            print(
                f"  [RECENT] RMSE: {rec_m['RMSE']:.4f} | MAE: {rec_m['MAE']:.4f} | "
                f"R²: {rec_m['R2']:.4f} | NSE: {rec_m['NSE']:.4f} | KGE: {rec_m['KGE']:.4f} | "
                f"PBIAS: {rec_m['PBIAS']:.2f}%"
            )

        baseline_results[name] = entry

    print("=" * 50)
    return baseline_results


def compute_regime_metrics(y_true, y_pred):
    """Compute error metrics across drought, wet, and moderate/normal SPEI regimes."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    regimes = {
        "Drought (SPEI < -1)": y_true < -1.0,
        "Wet (SPEI > +1)": y_true > 1.0,
        "Moderate/Normal (-1 to +1)": (y_true >= -1.0) & (y_true <= 1.0),
    }

    rows = []
    for regime_name, mask in regimes.items():
        n = int(np.sum(mask))
        if n > 0:
            err = y_pred[mask] - y_true[mask]
            bias = float(np.mean(err))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
        else:
            bias = np.nan
            rmse = np.nan
            mae = np.nan

        rows.append({
            "Regime": regime_name,
            "N": n,
            "Bias (pred - obs)": round(bias, 4) if not np.isnan(bias) else np.nan,
            "RMSE": round(rmse, 4) if not np.isnan(rmse) else np.nan,
            "MAE": round(mae, 4) if not np.isnan(mae) else np.nan,
        })

    return pd.DataFrame(rows)


def save_regime_error_table(split_evaluations, output_csv_path):
    """Print regime error breakdowns for given splits and save combined CSV."""
    print("\n" + "=" * 65)
    print("EXTREME & REGIME-SPECIFIC ERROR ANALYSIS (BIAS & RMSE)")
    print("=" * 65)

    all_regime_dfs = []

    for split_label, y_eval, model_preds in split_evaluations:
        print(f"\n--- {split_label} ---")
        for model_name, pred_vals in model_preds.items():
            df_reg = compute_regime_metrics(y_eval, pred_vals)
            df_reg.insert(0, "Model", model_name)
            df_reg.insert(0, "Period", split_label)
            all_regime_dfs.append(df_reg)

            print(f"\n[{model_name}]")
            print(df_reg[["Regime", "N", "Bias (pred - obs)", "RMSE", "MAE"]].to_string(index=False))

    regime_results_df = pd.concat(all_regime_dfs, ignore_index=True)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    regime_results_df.to_csv(output_csv_path, index=False)

    print("\n" + "=" * 65)
    print(f"Saved regime-specific error metrics to:\n  {output_csv_path}")
    print("=" * 65)
    return regime_results_df


def evaluate_drought_categories(y_true, y_pred, model_name="Model", save_to_csv=True, output_dir="output/tables"):
    """Evaluate binned SPEI drought categories and optionally export classification & confusion CSVs."""
    if save_to_csv and output_dir:
        os.makedirs(output_dir, exist_ok=True)

    y_true_clipped = np.clip(y_true, -4.0, 4.0)
    y_pred_clipped = np.clip(y_pred, -4.0, 4.0)

    bins = [-4.0, -2.0, -1.5, -0.5, 0.5, 4.0]
    labels = [4, 3, 2, 1, 0]
    category_names = [
        "Wet (> 0.5)",
        "Normal (-0.5 to 0.5)",
        "Moderate (-1.5 to -0.5)",
        "Severe (-2.0 to -1.5)",
        "Extreme (<= -2.0)",
    ]

    y_true_cat = pd.cut(y_true_clipped, bins=bins, labels=labels, right=True, include_lowest=True).astype(int)
    y_pred_cat = pd.cut(y_pred_clipped, bins=bins, labels=labels, right=True, include_lowest=True).astype(int)

    print(f"\n{'=' * 20} {model_name} - 5-Category Drought Evaluation {'=' * 20}")

    all_labels = [0, 1, 2, 3, 4]
    cm = confusion_matrix(y_true_cat, y_pred_cat, labels=all_labels)
    print("\nConfusion Matrix (Rows: True, Cols: Predicted):")
    print(cm)

    cm_df = pd.DataFrame(
        cm,
        index=[f"True: {c}" for c in category_names],
        columns=[f"Pred: {c}" for c in category_names],
    )

    report_dict = classification_report(
        y_true_cat,
        y_pred_cat,
        labels=all_labels,
        target_names=category_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    report_text = classification_report(
        y_true_cat,
        y_pred_cat,
        labels=all_labels,
        target_names=category_names,
        digits=4,
        zero_division=0,
    )
    print("\nClassification Report:")
    print(report_text)

    report_df = pd.DataFrame(report_dict).transpose()

    if save_to_csv:
        clean_model_name = model_name.lower().replace(" ", "_")
        report_path = os.path.join(output_dir, f"{clean_model_name}_classification_report.csv")
        cm_path = os.path.join(output_dir, f"{clean_model_name}_confusion_matrix.csv")
        full_path = os.path.join(output_dir, f"{clean_model_name}_full_evaluation.csv")

        report_df.to_csv(report_path)
        cm_df.to_csv(cm_path)

        with open(full_path, "w") as f:
            f.write(f"=== {model_name} Classification Report ===\n")
            report_df.to_csv(f)
            f.write("\n=== Confusion Matrix ===\n")
            cm_df.to_csv(f)

        print(f"\n[INFO] Saved classification results to folder: {output_dir}")

    return cm_df, report_df


def plot_normalized_confusion_matrices(y_true, y_pred_rf, y_pred_xgb, output_path, show_plot=False):
    """Plot side-by-side normalized 5-category drought confusion matrices for RF and XGBoost."""
    with plt.rc_context({
        "font.size": 9,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }):
        y_true_clipped = np.clip(y_true, -4.0, 4.0)
        y_rf_clipped = np.clip(y_pred_rf, -4.0, 4.0)
        y_xgb_clipped = np.clip(y_pred_xgb, -4.0, 4.0)

        bins = [-4.0, -2.0, -1.5, -1.0, 0.0, 4.0]
        labels_idx = [4, 3, 2, 1, 0]
        class_names = [
            "Wet\n(> 0.0)",
            "Normal\n(-1.0 to 0
