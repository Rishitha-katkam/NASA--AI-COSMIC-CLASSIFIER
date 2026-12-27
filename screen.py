
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "data" / "raw" / "planets.csv"
OUTPUT_DIR = ROOT / "data" / "processed"

def add_estimates(df, albedo=0.3):
    df = df.copy()

    lum = 10 ** df["st_lum"]
    a = df["pl_orbsmax"].where(df["pl_orbsmax"] > 0)

    df["teq_est"] = (
        278.5 * (1 - albedo) ** 0.25
        * lum ** 0.25 / np.sqrt(a)
    )

    df["insol_est"] = lum / a**2
    df["insol_used"] = df["pl_insol"].fillna(df["insol_est"])

    return df


RULES = [
    ("Radius 0.5 to 1.6 Earth", "pl_rade", 0.5, 1.6, 40),
    ("Stellar flux 0.35 to 1.7 Earth", "insol_used", 0.35, 1.7, 40),
    ("Star 3900 to 6300 K", "st_teff", 3900, 6300, 20),
]


def score(df):
    df = df.copy()
    df["score"] = 0
    df["rules_with_data"] = 0

    for _, col, lo, hi, pts in RULES:
        df["score"] += df[col].between(lo, hi).astype(int) * pts
        df["rules_with_data"] += df[col].notna().astype(int)

    return df


def main():
    print("Loading NASA Exoplanet data...")

    df = pd.read_csv(INPUT_FILE)

    print("Total planets:", len(df))

    df = add_estimates(df)
    df = score(df)

    df["screening_result"] = np.where(
        df["rules_with_data"] == 3,
        "Complete screening",
        "Incomplete data"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "screened_planets.csv"
    df.to_csv(output_file, index=False)

    print("\nSCREENING COMPLETED!")
    print("Total planets:", len(df))
    print("Output saved:", output_file)

    print("\nScore distribution:")
    print(df["score"].value_counts().sort_index())

    print("\nTop 10 planets by screening score:")

    columns = [
        "pl_name",
        "pl_rade",
        "insol_used",
        "st_teff",
        "teq_est",
        "score",
        "rules_with_data"
    ]

    print(
        df.sort_values("score", ascending=False)[columns]
        .head(10).to_string(index=False)
    )


if __name__ == "__main__":
    main()
