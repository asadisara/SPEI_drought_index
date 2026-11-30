## `figures/plot_combined_spei_precipitation.py`

```python
import os
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd

# -----------------------------
# Configuration (relative paths)
# -----------------------------
DATA_DIR = os.path.join("data")
OUTPUT_DIR = os.path.join("output", "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)

ISLANDS = [
    ("lapalma", "La Palma"),
    ("tenerife", "Tenerife"),
    ("grancanaria", "Gran Canaria"),
    ("lanzarote", "Lanzarote"),
    ("fuerteventura", "Fuerteventura"),
    ("lagomera", "La Gomera"),
    ("hierro", "El Hierro"),
]

SPEI3_TEMPLATE = os.path.join(DATA_DIR, "spei3_actual_vs_predictions_full_{}.csv")
SPEI6_TEMPLATE = os.path.join(DATA_DIR, "spei6_actual_vs_predictions_full_{}.csv")
PRECIP_PATH = os.path.join(DATA_DIR, "annualprecipitation.csv")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "combined_spei_precipitation_panels.png")


def _get_actual_column(df, scale_label):
    """Return the actual SPEI column regardless of uppercase/lowercase formatting."""
    for candidate in (f"Actual {scale_label.upper()}", f"Actual {scale_label.lower()}", "Actual"):
        if candidate in df.columns:
            return candidate
    raise KeyError(f"Could not find actual SPEI column for {scale_label} in columns: {list(df.columns)}")


def main():
    df_precip = pd.read_csv(PRECIP_PATH).set_index("year")
    df_smooth = df_precip.rolling(window=5).mean()

    fig = plt.figure(figsize=(24, 36))
    plt.rcParams["xtick.labelsize"] = 24
    plt.rcParams["ytick.labelsize"] = 24

    gs = gridspec.GridSpec(
        2,
        1,
        height_ratios=[8, 1.6],
        hspace=0.10,
    )

    # ---- Panel a: 7x2 SPEI-3 and SPEI-6 ----
    panel_a_label = fig.add_subplot(gs[0])
    panel_a_label.axis("off")
    panel_a_label.text(
        -0.015,
        1.04,
        "a)",
        transform=panel_a_label.transAxes,
        fontsize=28,
        fontweight="bold",
    )

    gs_a = gridspec.GridSpecFromSubplotSpec(
        len(ISLANDS),
        2,
        subplot_spec=gs[0],
        hspace=0.38,
        wspace=0.08,
    )

    axes = [[fig.add_subplot(gs_a[i, j]) for j in range(2)] for i in range(len(ISLANDS))]

    for i, (slug, display_name) in enumerate(ISLANDS):
        spei3 = pd.read_csv(SPEI3_TEMPLATE.format(slug), parse_dates=["Date"]).sort_values("Date")
        spei6 = pd.read_csv(SPEI6_TEMPLATE.format(slug), parse_dates=["Date"]).sort_values("Date")

        col3 = _get_actual_column(spei3, "spei3")
        col6 = _get_actual_column(spei6, "spei6")

        ax3 = axes[i][0]
        ax3.fill_between(
            spei3["Date"],
            spei3[col3],
            0,
            where=(spei3[col3] >= 0),
            color="blue",
            alpha=0.6,
        )
        ax3.fill_between(
            spei3["Date"],
            spei3[col3],
            0,
            where=(spei3[col3] < 0),
            color="red",
            alpha=0.6,
        )
        ax3.plot(spei3["Date"], spei3[col3], color="black", linewidth=1.2)
        ax3.axhline(0, color="black", linestyle="--")
        ax3.set_ylim(-3, 3)
        ax3.set_title(f"SPEI-3 – {display_name}", fontsize=28)

        ax6 = axes[i][1]
        ax6.fill_between(
            spei6["Date"],
            spei6[col6],
            0,
            where=(spei6[col6] >= 0),
            color="blue",
            alpha=0.6,
        )
        ax6.fill_between(
            spei6["Date"],
            spei6[col6],
            0,
            where=(spei6[col6] < 0),
            color="red",
            alpha=0.6,
        )
        ax6.plot(spei6["Date"], spei6[col6], color="black", linewidth=1.2)
        ax6.axhline(0, color="black", linestyle="--")
        ax6.set_ylim(-3, 3)
        ax6.set_title(f"SPEI-6 – {display_name}", fontsize=28)

    # ---- Panel b: Smoothed Annual Precipitation ----
    panel_b = fig.add_subplot(gs[1])
    panel_b.text(
        -0.015,
        1.05,
        "b)",
        transform=panel_b.transAxes,
        fontsize=28,
        fontweight="bold",
    )

    for _, display_name in ISLANDS:
        if display_name in df_smooth.columns:
            panel_b.plot(df_smooth.index, df_smooth[display_name], label=display_name)

    panel_b.set_title("Smoothed Annual Precipitation (5-year rolling mean)", fontsize=28)
    panel_b.set_xlabel("Year", fontsize=24)
    panel_b.set_ylabel("Precipitation (mm)", fontsize=24)
    panel_b.legend(
        loc="upper right",
        ncol=4,
        fontsize=24,
        framealpha=0.85,
        facecolor="white",
        edgecolor="black",
    )
    panel_b.grid(alpha=0.3)

    plt.subplots_adjust(left=0.06, right=0.98, bottom=0.03, top=0.96)
    plt.savefig(OUTPUT_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved combined figure to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
```

## `figures/plot_spei_scatter_all_islands.py`

```python
import os
import matplotlib.pyplot as plt
import pandas as pd

# -----------------------------
# Configuration (relative paths)
# -----------------------------
DATA_DIR = os.path.join("data")
OUTPUT_DIR = os.path.join("output", "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)

ISLANDS = {
    "lapalma": "La Palma",
    "hierro": "El Hierro",
    "grancanaria": "Gran Canaria",
    "fuerteventura": "Fuerteventura",
    "lagomera": "La Gomera",
    "lanzarote": "Lanzarote",
    "tenerife": "Tenerife",
}

SPEI3_TEMPLATE = os.path.join(DATA_DIR, "spei3_actual_vs_predictions_full_{}.csv")
SPEI6_TEMPLATE = os.path.join(DATA_DIR, "spei6_actual_vs_predictions_full_{}.csv")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "spei_scatter_predictions_all_islands.png")


def _get_actual_column(df, scale_label):
    """Return the actual SPEI column regardless of uppercase/lowercase formatting."""
    for candidate in (f"Actual {scale_label.upper()}", f"Actual {scale_label.lower()}", "Actual"):
        if candidate in df.columns:
            return candidate
    raise KeyError(f"Could not find actual SPEI column for {scale_label} in columns: {list(df.columns)}")


def main():
    fig, axes = plt.subplots(nrows=len(ISLANDS), ncols=2, figsize=(14, 28))

    for row, (island_slug, island_name) in enumerate(ISLANDS.items()):
        spei3_df = pd.read_csv(SPEI3_TEMPLATE.format(island_slug), parse_dates=["Date"])
        spei6_df = pd.read_csv(SPEI6_TEMPLATE.format(island_slug), parse_dates=["Date"])

        col3 = _get_actual_column(spei3_df, "spei3")
        col6 = _get_actual_column(spei6_df, "spei6")

        all_values = pd.concat(
            [
                spei3_df[[col3, "Random Forest Prediction", "XGBoost Prediction"]].rename(columns={col3: "Actual"}),
                spei6_df[[col6, "Random Forest Prediction", "XGBoost Prediction"]].rename(columns={col6: "Actual"}),
            ],
            axis=0,
        )
        ymin, ymax = all_values.min().min(), all_values.max().max()

        ax3 = axes[row, 0]
        ax3.scatter(
            spei3_df[col3],
            spei3_df["Random Forest Prediction"],
            alpha=0.5,
            label="Random Forest",
            color="firebrick",
            marker="o",
        )
        ax3.scatter(
            spei3_df[col3],
            spei3_df["XGBoost Prediction"],
            alpha=0.5,
            label="XGBoost",
            color="dodgerblue",
            marker="x",
        )
        ax3.plot([ymin, ymax], [ymin, ymax], color="gray", linestyle="--", linewidth=1.5, label="1:1 Line")
        ax3.set_title(f"{island_name} – SPEI3", loc="center", fontsize=16, fontweight="bold", pad=10)
        ax3.set_xlim(ymin, ymax)
        ax3.set_ylim(ymin, ymax)
        ax3.grid(True, linestyle=":", alpha=0.6)
        ax3.set_ylabel("Predicted SPEI3", fontsize=14)

        ax6 = axes[row, 1]
        ax6.scatter(
            spei6_df[col6],
            spei6_df["Random Forest Prediction"],
            alpha=0.5,
            label="Random Forest",
            color="firebrick",
            marker="o",
        )
        ax6.scatter(
            spei6_df[col6],
            spei6_df["XGBoost Prediction"],
            alpha=0.5,
            label="XGBoost",
            color="dodgerblue",
            marker="x",
        )
        ax6.plot([ymin, ymax], [ymin, ymax], color="gray", linestyle="--", linewidth=1.5, label="1:1 Line")
        ax6.set_title(f"{island_name} – SPEI6", loc="center", fontsize=16, fontweight="bold", pad=10)
        ax6.set_xlim(ymin, ymax)
        ax6.set_ylim(ymin, ymax)
        ax6.grid(True, linestyle=":", alpha=0.6)
        ax6.set_ylabel("Predicted SPEI6", fontsize=14)

        if row == len(ISLANDS) - 1:
            ax3.set_xlabel("Actual SPEI3", fontsize=14)
            ax6.set_xlabel("Actual spei6", fontsize=14)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.980),
        ncol=3,
        fontsize=14,
        frameon=True,
        edgecolor="black",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved scatter figure to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
```
