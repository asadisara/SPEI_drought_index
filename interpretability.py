import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer


def _extract_single_instance_shap(shap_values):
    """Extract a 1D feature-level SHAP vector for a single sample."""
    if isinstance(shap_values, list):
        s_vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    elif hasattr(shap_values, "values"):
        s_vals = shap_values.values
    else:
        s_vals = shap_values

    s_vals = np.asarray(s_vals)
    if s_vals.ndim == 3:
        return s_vals[0, 0, :]
    if s_vals.ndim == 2:
        return s_vals[0, :]
    if s_vals.ndim == 1:
        return s_vals
    return s_vals.flatten()


def _extract_matrix_shap(shap_values):
    """Extract a 2D (samples, features) SHAP array for global importance."""
    if hasattr(shap_values, "values"):
        vals = shap_values.values
    elif isinstance(shap_values, list):
        vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        vals = shap_values

    vals = np.asarray(vals)
    if vals.ndim == 3:
        return vals[0]
    return vals


def generate_global_shap_outputs(
    X_eval,
    rf_model,
    xgb_model,
    plots_dir,
    tables_dir,
    tag="",
    show_plot=False,
):
    """Generate global SHAP summary plots and mean absolute SHAP CSV rankings."""
    print("\n" + "=" * 50)
    print("GENERATING GLOBAL SHAP SUMMARY PLOTS & IMPORTANCE RANKINGS")
    print("=" * 50)

    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    rf_estimator = rf_model.named_steps["rf"] if hasattr(rf_model, "named_steps") else rf_model
    xgb_estimator = xgb_model.named_steps["xgb"] if hasattr(xgb_model, "named_steps") else xgb_model

    explainer_rf = shap.TreeExplainer(rf_estimator)
    shap_values_rf = explainer_rf(X_eval)

    explainer_xgb = shap.TreeExplainer(xgb_estimator)
    shap_values_xgb = explainer_xgb(X_eval)

    suffix = f"_{tag}" if tag else ""

    # 1. Random Forest global SHAP
    fig_rf = plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_rf, X_eval, show=False)
    plt.title("SHAP Global Summary Plot - Random Forest", fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    rf_plot_path = os.path.join(plots_dir, f"shap_summary_random_forest{suffix}.png")
    plt.savefig(rf_plot_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close(fig_rf)

    rf_matrix = _extract_matrix_shap(shap_values_rf)
    mean_abs_rf = pd.DataFrame({
        "Feature": X_eval.columns,
        "Mean_Abs_SHAP": np.mean(np.abs(rf_matrix), axis=0),
    }).sort_values(by="Mean_Abs_SHAP", ascending=False)

    # 2. XGBoost global SHAP
    fig_xgb = plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values_xgb, X_eval, show=False)
    plt.title("SHAP Global Summary Plot - XGBoost", fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    xgb_plot_path = os.path.join(plots_dir, f"shap_summary_xgboost{suffix}.png")
    plt.savefig(xgb_plot_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    plt.close(fig_xgb)

    xgb_matrix = _extract_matrix_shap(shap_values_xgb)
    mean_abs_xgb = pd.DataFrame({
        "Feature": X_eval.columns,
        "Mean_Abs_SHAP": np.mean(np.abs(xgb_matrix), axis=0),
    }).sort_values(by="Mean_Abs_SHAP", ascending=False)

    print("\n--- Random Forest: Top 5 Features by Mean Absolute SHAP ---")
    print(mean_abs_rf.head(5).to_string(index=False))

    print("\n--- XGBoost: Top 5 Features by Mean Absolute SHAP ---")
    print(mean_abs_xgb.head(5).to_string(index=False))

    mean_abs_rf.to_csv(os.path.join(tables_dir, f"rf_mean_abs_shap_ranking{suffix}.csv"), index=False)
    mean_abs_xgb.to_csv(os.path.join(tables_dir, f"xgb_mean_abs_shap_ranking{suffix}.csv"), index=False)

    print("\nSHAP summary plots saved and rankings exported to CSV!")
    print("=" * 50)
    return mean_abs_rf, mean_abs_xgb


def create_shap_force_plot(
    shap_values,
    instance,
    feature_names,
    model_name,
    date,
    output_dir,
    tag="",
    figsize=(3.2, 2.2),
    show_plot=False,
):
    """Create a horizontal local SHAP contribution plot for a single observation."""
    s_vals = _extract_single_instance_shap(shap_values)

    with plt.style.context({"font.size": 6}):
        fig, ax = plt.subplots(figsize=figsize)

        feature_order = np.argsort(np.abs(s_vals))
        top_n = min(10, len(feature_order))
        top_features = feature_order[-top_n:]
        top_shap = s_vals[top_features]

        colors = ["red" if val > 0 else "blue" for val in top_shap]
        ax.barh(
            range(len(top_features)),
            top_shap,
            color=colors,
            edgecolor="black",
            linewidth=0.8,
        )

        labels = [
            f"{feature_names[top_features[idx]]} (val: {instance.iloc[0, top_features[idx]]:.2f}) [shap: {top_shap[idx]:.2f}]"
            for idx in range(len(top_features))
        ]
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(labels, fontsize=6)

        ax.set_xlabel("SHAP value", fontsize=6, fontweight="bold")
        ax.set_title(f"{model_name} — {date}", fontsize=6, fontweight="bold")

        max_val = float(np.max(np.abs(top_shap))) if len(top_shap) > 0 else 0.0
        if max_val == 0.0:
            max_val = 1.0
        ax.set_xlim(-max_val * 1.25, max_val * 1.25)
        ax.tick_params(axis="x", labelsize=6)

        plt.tight_layout()
        os.makedirs(output_dir, exist_ok=True)
        suffix = f"_{tag}" if tag else ""
        save_path = os.path.join(output_dir, f"shap_force_plot_{model_name}_{date}{suffix}.png")
        plt.savefig(save_path, dpi=600, bbox_inches="tight")
        if show_plot:
            plt.show()
        plt.close(fig)


def generate_interpretability_outputs(
    X,
    rf_model,
    xgb_model,
    indices,
    output_dir,
    tag="",
    show_plot=False,
):
    """Generate local SHAP plots and LIME HTML explanations for selected dates."""
    if not indices:
        return

    rf_estimator = rf_model.named_steps["rf"] if hasattr(rf_model, "named_steps") else rf_model
    xgb_estimator = xgb_model.named_steps["xgb"] if hasattr(xgb_model, "named_steps") else xgb_model

    explainer_rf = shap.TreeExplainer(rf_estimator)
    explainer_xgb = shap.TreeExplainer(xgb_estimator)

    lime_explainer = LimeTabularExplainer(
        X.values,
        feature_names=X.columns,
        mode="regression",
        random_state=42,
    )

    os.makedirs(output_dir, exist_ok=True)
    suffix = f"_{tag}" if tag else ""

    for idx in indices:
        if idx not in X.index:
            continue

        print(f"Generating explanations for {idx}")
        instance = X.loc[[idx]]

        shap_rf = explainer_rf.shap_values(instance)
        shap_xgb = explainer_xgb.shap_values(instance)

        create_shap_force_plot(
            shap_rf,
            instance,
            X.columns,
            "Random Forest",
            idx.date(),
            output_dir,
            tag=tag,
            show_plot=show_plot,
        )
        create_shap_force_plot(
            shap_xgb,
            instance,
            X.columns,
            "XGBoost",
            idx.date(),
            output_dir,
            tag=tag,
            show_plot=show_plot,
        )

        lime_rf = lime_explainer.explain_instance(instance.values[0], rf_model.predict, num_features=10)
        lime_xgb = lime_explainer.explain_instance(instance.values[0], xgb_model.predict, num_features=10)

        lime_rf.save_to_file(os.path.join(output_dir, f"lime_explanation_rf{suffix}_{idx.date()}.html"))
        lime_xgb.save_to_file(os.path.join(output_dir, f"lime_explanation_xgb{suffix}_{idx.date()}.html"))
