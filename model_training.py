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
