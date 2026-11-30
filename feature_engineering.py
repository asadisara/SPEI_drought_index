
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
