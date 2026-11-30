import os
import numpy as np
import matplotlib.pyplot as plt


def find_extrema(series, n_abs=2):
    """Identify local max/min extrema and top-N absolute extrema in a SPEI series."""
    diff = series.diff()
    max_candidates = series[(diff.shift(-1) < 0) & (diff > 0)]
    min_candidates = series[(diff.shift(-1) > 0) & (diff < 0)]

    pos_max = max_candidates[max_candidates > 0]
    neg_min = min_candidates[min_candidates < 0]

    real_max = pos_max.idxmax() if not pos_max.empty else None
    real_min = neg_min.idxmin() if not neg_min.empty else None

    max_abs_indices = sorted(
        max_candidates.index, key=lambda x: abs(series.loc[x]), reverse=True
    )[:n_abs]
    min_abs_indices = sorted(
        min_candidates.index, key=lambda x: abs(series.loc[x]), reverse=True
    )[:n_abs]

    return {
        "real_max": real_max,
        "real_min": real_min,
        "top_max_abs": max_abs_indices,
        "top_min_abs": min_abs_indices,
    }


def find_midpoints(series, start_date):
    """Find top 3 transition midpoints along monotonic segments after start_date."""
    values = series.values
    index = series.index
    mid_candidates = []

    i = 0
    while i < len(values) - 2:
        if values[i] < values[i + 1]:
            start = i
            while i < len(values) - 1 and values[i] < values[i + 1]:
                i += 1
            end = i
        elif values[i] > values[i + 1]:
            start = i
            while i < len(values) - 1 and values[i] > values[i + 1]:
                i += 1
            end = i
        else:
            i += 1
            continue

        if end > start + 1:
            start_val = values[start]
            end_val = values[end]
            mid_val = (start_val + end_val) / 2

            segment = values[start + 1:end]
            segment_idx = index[start + 1:end]
            diffs = np.abs(segment - mid_val)
            best_j = int(np.argmin(diffs))
            mid_index = segment_idx[best_j]
            excursion = abs(end_val - start_val)
            mid_candidates.append((mid_index, excursion))

    mid_candidates = [(idx, diff) for idx, diff in mid_candidates if idx >= start_date]
    mid_candidates_sorted = sorted(mid_candidates, key=lambda x: x[1], reverse=True)[:3]

    return [idx for idx, _ in mid_candidates_sorted]


def plot_extrema_series(
    series,
    max_indices,
    min_indices,
    mid_indices,
    spei_label,
    island_name,
    output_path,
    show_plot=False,
):
    """Plot SPEI time series with highlighted maxima, minima, and midpoints."""
    valid_max = [idx for idx in max_indices if idx is not None and idx in series.index]
    valid_min = [idx for idx in min_indices if idx is not None and idx in series.index]
    valid_mid = [idx for idx in mid_indices if idx is not None and idx in series.index]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(series.index, series.values, label=spei_label)

    if valid_max:
        ax.scatter(
            valid_max,
            series.loc[valid_max],
            color="red",
            label="Maxima",
            zorder=5,
            s=50,
        )
    if valid_min:
        ax.scatter(
            valid_min,
            series.loc[valid_min],
            color="green",
            label="Minima",
            zorder=5,
            s=50,
        )
    if valid_mid:
        ax.scatter(
            valid_mid,
            series.loc[valid_mid],
            color="blue",
            label="Midpoints",
            zorder=5,
            s=50,
        )

    ax.set_title(
        f"{spei_label} Time Series with Highlighted Extrema and Midpoints (Last 10 Years) in {island_name}"
    )
    ax.set_xlabel("Date")
    ax.set_ylabel(spei_label)
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300)
    if show_plot:
        plt.show()
    plt.close(fig)
