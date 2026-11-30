import os
from datetime import timedelta

import pandas as pd
import matplotlib.pyplot as plt

from feature_engineering import create_features, split_temporal_data
from model_training import (
    get_timeseries_cv,
    build_pipelines,
    get_param_grids,
    train_models,
    analyze_hyperparameter_sensitivity,
    plot_xgboost_learning_curve,
    compute_prediction_intervals,
    plot_prediction_intervals,
)
from evaluation import (
    evaluate_model,
    evaluate_timeseries_cv,
    evaluate_baselines,
    save_regime_error_table,
    evaluate_drought_categories,
    plot_normalized_confusion_matrices,
)
from extrema_detection import find_extrema, find_midpoints, plot_extrema_series
from interpretability import (
    generate_global_shap_outputs,
    generate_interpretability_outputs,
)


# -----------------------------
# Configuration
# -----------------------------
ISLAND_NAME = "Tenerife"
SPEI_SCALE = "SPEI3"
CUTOFF_DATE = "2018-09-01"

DATA_PATH = os.path.join("data", f"Date_{ISLAND_NAME.lower()}_{SPEI_SCALE.lower()}.csv")
OUTPUT_DIR = "output"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
EXPLAIN_DIR = os.path.join(OUTPUT_DIR, "explanations")

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)
os.makedirs(EXPLAIN_DIR, exist_ok=True)

FILE_TAG = f"{ISLAND_NAME.lower()}_{SPEI_SCALE.lower()}"


# -----------------------------
# 1. Load data & feature engineering
# -----------------------------
raw_data = pd.read_csv(DATA_PATH, parse_dates=["Date"])
raw_data.set_index("Date", inplace=True)
raw_data.sort_index(inplace=True)

end_date = raw_data.index[-1]
start_date = end_date - timedelta(days=365.25 * 10)

featured_data = create_features(raw_data, lags=12)
splits = split_temporal_data(featured_data, cutoff_date=CUTOFF_DATE, train_ratio=0.8, verbose=True)

historical_data = splits["historical_data"]
X_hist = splits["X_hist"]
y_hist = splits["y_hist"]
X_train = splits["X_train"]
y_train = splits["y_train"]
X_test_hist = splits["X_test_hist"]
y_test_hist = splits["y_test_hist"]
X_recent = splits["X_recent"]
y_recent = splits["y_recent"]


# -----------------------------
# 2. Model training & CV
# -----------------------------
tscv = get_timeseries_cv(n_splits=5)
rf_pipeline, xgb_pipeline = build_pipelines()
rf_param_grid, xgb_param_grid = get_param_grids()

rf_random, xgb_random = train_models(
    X_train,
    y_train,
    rf_pipeline,
    xgb_pipeline,
    rf_param_grid,
    xgb_param_grid,
    cv=tscv,
    n_iter=20,
)

analyze_hyperparameter_sensitivity(
    {"Random Forest": rf_random, "XGBoost": xgb_random},
    top_n=5,
)

rf_model = rf_random.best_estimator_
xgb_model = xgb_random.best_estimator_

evaluate_timeseries_cv(
    {"Random Forest": rf_model, "XGBoost": xgb_model},
    X_train=X_train,
    y_train=y_train,
    cv=tscv,
)

plot_xgboost_learning_curve(
    xgb_best_params=xgb_random.best_params_,
    X_train=X_train,
    y_train=y_train,
    cv=tscv,
    output_path=os.path.join(PLOTS_DIR, f"xgb_learning_curve_dual_axis_{FILE_TAG}.png"),
    show_plot=False,
)


# -----------------------------
# 3. Predictions & export
# -----------------------------
rf_pred_hist = rf_model.predict(X_hist)
xgb_pred_hist = xgb_model.predict(X_hist)

rf_pred_test = rf_model.predict(X_test_hist)
xgb_pred_test = xgb_model.predict(X_test_hist)

rf_pred_recent = rf_model.predict(X_recent) if len(X_recent) > 0 else pd.Series(dtype=float)
xgb_pred_recent = xgb_model.predict(X_recent) if len(X_recent) > 0 else pd.Series(dtype=float)

comparison_df = pd.DataFrame({
    "Date": historical_data.index,
    f"Actual {SPEI_SCALE.lower()}": y_hist,
    "Random Forest Prediction": rf_pred_hist,
    "XGBoost Prediction": xgb_pred_hist,
})
comparison_df.to_csv(
    os.path.join(TABLES_DIR, f"{SPEI_SCALE.lower()}_actual_vs_predictions_full_{FILE_TAG}.csv"),
    index=False,
)


# -----------------------------
# 4. Baselines & model evaluation
# -----------------------------
evaluate_baselines(
    X_train=X_train,
    y_train=y_train,
    X_test=X_test_hist,
    y_test=y_test_hist,
    X_recent=X_recent if len(X_recent) > 0 else None,
    y_recent=y_recent if len(y_recent) > 0 else None,
)

results_full = {
    "Random Forest": evaluate_model(rf_random, X_hist, y_hist),
    "XGBoost": evaluate_model(xgb_random, X_hist, y_hist),
}
results_train = {
    "Random Forest": evaluate_model(rf_random, X_train, y_train),
    "XGBoost": evaluate_model(xgb_random, X_train, y_train),
}
results_test = {
    "Random Forest": evaluate_model(rf_random, X_test_hist, y_test_hist),
    "XGBoost": evaluate_model(xgb_random, X_test_hist, y_test_hist),
}

print("\n" + "=" * 50)
print("Model Performance for the Whole Historical Data Set:")
print("=" * 50)
for name, metrics in results_full.items():
    print(f"\n{name}: {metrics} | Best Params: {rf_random.best_params_ if name == 'Random Forest' else xgb_random.best_params_}")

print("\nModel Performance for the Training Set:")
for name, metrics in results_train.items():
    print(f"{name}: {metrics}")

print("\nModel Performance for the Internal Test Set:")
for name, metrics in results_test.items():
    print(f"{name}: {metrics}")

if len(X_recent) > 0:
    print("\nRecent-Period Out-of-Time Validation Results:")
    for name, model_obj in [("Random Forest", rf_random), ("XGBoost", xgb_random)]:
        print(f"{name}: {evaluate_model(model_obj, X_recent, y_recent)}")


# -----------------------------
# 5. Regime & categorical drought evaluation
# -----------------------------
regime_splits = [
    ("Historical Test Set", y_test_hist, {"Random Forest": rf_pred_test, "XGBoost": xgb_pred_test}),
]
if len(X_recent) > 0:
    regime_splits.append(
        ("Recent Validation", y_recent, {"Random Forest": rf_pred_recent, "XGBoost": xgb_pred_recent})
    )

save_regime_error_table(
    split_evaluations=regime_splits,
    output_csv_path=os.path.join(TABLES_DIR, f"extreme_regime_error_analysis_{FILE_TAG}.csv"),
)

evaluate_drought_categories(
    y_test_hist,
    rf_pred_test,
    model_name="Random Forest",
    save_to_csv=True,
    output_dir=TABLES_DIR,
)
evaluate_drought_categories(
    y_test_hist,
    xgb_pred_test,
    model_name="XGBoost",
    save_to_csv=True,
    output_dir=TABLES_DIR,
)

plot_normalized_confusion_matrices(
    y_true=y_test_hist,
    y_pred_rf=rf_pred_test,
    y_pred_xgb=xgb_pred_test,
    output_path=os.path.join(PLOTS_DIR, f"drought_confusion_matrices_test_{FILE_TAG}.png"),
    show_plot=False,
)

if len(X_recent) > 0:
    plot_normalized_confusion_matrices(
        y_true=y_recent,
        y_pred_rf=rf_pred_recent,
        y_pred_xgb=xgb_pred_recent,
        output_path=os.path.join(PLOTS_DIR, f"drought_confusion_matrices_recent_{FILE_TAG}.png"),
        show_plot=False,
    )


# -----------------------------
# 6. Prediction & forecast plots + 80% prediction intervals
# -----------------------------
plt.figure(figsize=(14, 7))
plt.plot(historical_data.index, y_hist, label=f"Actual {SPEI_SCALE}", color="black", linewidth=2)
for name, model, color in [
    ("Random Forest", rf_model, "red"),
    ("XGBoost", xgb_model, "blue"),
]:
    plt.plot(
        X_train.index,
        model.predict(X_train),
        label=f"{name} (Train Fit)",
        linestyle="--",
        alpha=0.7,
        color=color,
    )
    plt.plot(
        X_test_hist.index,
        model.predict(X_test_hist),
        label=f"{name} (Test Prediction)",
        linestyle="-",
        linewidth=2,
        color=color,
    )
plt.title(f"{SPEI_SCALE} Time Series for {ISLAND_NAME}: Actual vs Model Predictions", fontsize=16)
plt.xlabel("Year", fontsize=12)
plt.ylabel(SPEI_SCALE, fontsize=12)
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, f"{SPEI_SCALE.lower()}_train_test_predictions_{FILE_TAG}.png"), dpi=300)
plt.close()

plt.figure(figsize=(12, 6))
plt.plot(historical_data.index, y_hist, label=f"Actual {SPEI_SCALE}")
plt.plot(historical_data.index, rf_pred_hist, label="Random Forest Prediction")
plt.plot(historical_data.index, xgb_pred_hist, label="XGBoost Prediction")
plt.title(f"{SPEI_SCALE} Time Series and Predictions ({ISLAND_NAME})", fontsize=16)
plt.xlabel("Year", fontsize=12)
plt.ylabel(SPEI_SCALE, fontsize=12)
plt.legend()
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, f"{SPEI_SCALE.lower()}_predictions_{FILE_TAG}.png"), dpi=300)
plt.close()

intervals_test = compute_prediction_intervals(
    rf_model=rf_model,
    xgb_best_params=xgb_random.best_params_,
    X_train=X_train,
    y_train=y_train,
    X_eval=X_test_hist,
    y_eval=y_test_hist,
)
plot_prediction_intervals(
    index=X_test_hist.index,
    y_true=y_test_hist,
    intervals=intervals_test,
    spei_label=SPEI_SCALE.lower(),
    output_path=os.path.join(PLOTS_DIR, f"drought_prediction_intervals_test_set_{FILE_TAG}.png"),
    show_plot=False,
)


# -----------------------------
# 7. Extrema, midpoints, and SHAP + LIME explanations
# -----------------------------
data_last_10_years = historical_data[historical_data.index >= start_date]
series_last_10 = data_last_10_years["Average"]

extrema = find_extrema(series_last_10, n_abs=2)
max_indices = [extrema["real_max"]] + extrema["top_max_abs"]
min_indices = [extrema["real_min"]] + extrema["top_min_abs"]
extrema_indices = sorted(list(set([i for i in max_indices + min_indices if i is not None])))
mid_indices = find_midpoints(series_last_10, start_date)
all_explanation_indices = sorted(set(extrema_indices + mid_indices))

if len(X_test_hist) > 0:
    generate_global_shap_outputs(
        X_eval=X_test_hist,
        rf_model=rf_model,
        xgb_model=xgb_model,
        plots_dir=PLOTS_DIR,
        tables_dir=TABLES_DIR,
        tag=FILE_TAG,
        show_plot=False,
    )

generate_interpretability_outputs(
    X=X_hist,
    rf_model=rf_model,
    xgb_model=xgb_model,
    indices=all_explanation_indices,
    output_dir=EXPLAIN_DIR,
    tag=FILE_TAG,
    show_plot=False,
)

plot_extrema_series(
    series=series_last_10,
    max_indices=max_indices,
    min_indices=min_indices,
    mid_indices=mid_indices,
    spei_label=SPEI_SCALE.lower(),
    island_name=ISLAND_NAME,
    output_path=os.path.join(PLOTS_DIR, f"time_series_with_extrema_last_10_years_{FILE_TAG}.png"),
    show_plot=False,
)

print("Analysis complete. Check the 'output' directory for generated files and visualizations.")
