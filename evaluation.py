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
            "Normal\n(-1.0 to 0.0)",
            "Moderate\n(-1.5 to -1.0)",
            "Severe\n(-2.0 to -1.5)",
            "Extreme\n(<= -2.0)",
        ]

        y_true_cat = pd.cut(y_true_clipped, bins=bins, labels=labels_idx, right=True, include_lowest=True).astype(int)
        y_rf_cat = pd.cut(y_rf_clipped, bins=bins, labels=labels_idx, right=True, include_lowest=True).astype(int)
        y_xgb_cat = pd.cut(y_xgb_clipped, bins=bins, labels=labels_idx, right=True, include_lowest=True).astype(int)

        all_labels = [0, 1, 2, 3, 4]
        cm_rf = confusion_matrix(y_true_cat, y_rf_cat, labels=all_labels, normalize="true") * 100
        cm_xgb = confusion_matrix(y_true_cat, y_xgb_cat, labels=all_labels, normalize="true") * 100

        fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

        sns.heatmap(
            cm_rf,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5,
            ax=axes[0],
            vmin=0,
            vmax=100,
        )
        axes[0].set_title("(a) Random Forest", fontweight="bold", pad=12)
        axes[0].set_xlabel("Predicted Drought Category", fontweight="bold")
        axes[0].set_ylabel("True Drought Category", fontweight="bold")

        sns.heatmap(
            cm_xgb,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            cbar=False,
            xticklabels=class_names,
            yticklabels=False,
            linewidths=0.5,
            ax=axes[1],
            vmin=0,
            vmax=100,
        )
        axes[1].set_title("(b) XGBoost", fontweight="bold", pad=12)
        axes[1].set_xlabel("Predicted Drought Category", fontweight="bold")

        fig.subplots_adjust(right=0.88, wspace=0.1)
        cbar_ax = fig.add_axes([0.91, 0.15, 0.02, 0.7])
        norm = plt.Normalize(vmin=0, vmax=100)
        sm = plt.cm.ScalarMappable(cmap="Blues", norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_label("Percentage per True Class (%)", fontweight="bold", fontsize=10)

        plt.suptitle(
            "Normalized Confusion Matrices for 5-Category Wet/Drought Classification",
            fontsize=13,
            fontweight="bold",
            y=1.03,
        )

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        if show_plot:
            plt.show()
        plt.close(fig)
