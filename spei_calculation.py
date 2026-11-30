import os
import pandas as pd
import scipy.stats as sps
import spei as si


def calculate_spei_series(
    input_csv_path,
    output_csv_path,
    date_col="date",
    precip_col="precip",
    pet_col="pet",
    timescales=(3, 6),
):
    """Calculate water balance (P - PET) and SPEI series using the Log-Logistic (Fisk) distribution."""
    df = pd.read_csv(input_csv_path, parse_dates=[date_col], index_col=date_col)
    df.sort_index(inplace=True)

    # Climatic water balance: D = P - PET
    water_balance = df[precip_col] - df[pet_col]

    for scale in timescales:
        df[f"SPEI_{scale}"] = si.spei(
            series=water_balance,
            dist=sps.fisk,
            timescale=scale,
        )

    out_dir = os.path.dirname(output_csv_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(output_csv_path)
    return df


if __name__ == "__main__":
    ISLAND_SLUG = "elhierro"
    INPUT_PATH = os.path.join("data", f"{ISLAND_SLUG}.csv")
    OUTPUT_PATH = os.path.join("output", "tables", f"{ISLAND_SLUG}_spei_extended_2024.csv")

    spei_df = calculate_spei_series(
        input_csv_path=INPUT_PATH,
        output_csv_path=OUTPUT_PATH,
        timescales=(3, 6),
    )
    print(f"SPEI-3 and SPEI-6 successfully calculated and saved to: {OUTPUT_PATH}")
    print(spei_df.tail(10))
