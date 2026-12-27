

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from screen import add_estimates

ROOT = Path(__file__).resolve().parent

INPUT_FILE = ROOT / "data" / "raw" / "planets.csv"
OUTPUT_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

MODEL_FILE = MODEL_DIR / "exoplanet_cluster_model.joblib"
RESULT_FILE = OUTPUT_DIR / "clustered_planets.csv"
METRICS_FILE = ROOT / "artifacts" / "model_metrics.json"

N_CLUSTERS = 4
RANDOM_STATE = 42


def prepare_features(df):
    """Create numerical features for unsupervised clustering."""

    features = pd.DataFrame(index=df.index)

    radius = pd.to_numeric(df["pl_rade"], errors="coerce")
    period = pd.to_numeric(df["pl_orbper"], errors="coerce")
    flux = pd.to_numeric(df["insol_used"], errors="coerce")
    temperature = pd.to_numeric(df["st_teff"], errors="coerce")

    features["log_radius"] = np.log10(radius.where(radius > 0))
    features["log_orbital_period"] = np.log10(
        period.where(period > 0)
    )
    features["log_stellar_flux"] = np.log10(
        flux.where(flux > 0)
    )
    features["stellar_temperature"] = temperature

    features = features.replace([np.inf, -np.inf], np.nan)

    # Remove features that contain no usable measurements.
    features = features.dropna(axis=1, how="all")

    return features


def main():
    print("=" * 55)
    print("EXOPLANET MACHINE LEARNING MODEL")
    print("=" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "NASA dataset not found. Run python fetch.py first."
        )

    print("\n1. Loading NASA dataset...")

    df = pd.read_csv(INPUT_FILE)
    print("Total records:", len(df))

    print("\n2. Preparing astronomical features...")

    df = add_estimates(df)
    features = prepare_features(df)

    if len(features.columns) < 2:
        raise ValueError(
            "Not enough usable astronomical features."
        )

    valid_rows = features.notna().any(axis=1)
    features = features.loc[valid_rows]
    df = df.loc[valid_rows].copy()

    if len(features) <= N_CLUSTERS:
        raise ValueError("Not enough usable planets for clustering.")

    print("Usable planets:", len(features))
    print("Features:", list(features.columns))

    print("\n3. Building machine-learning pipeline...")

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(
            n_clusters=N_CLUSTERS,
            random_state=RANDOM_STATE,
            n_init=20
        ))
    ])

    print("\n4. Training K-Means model...")

    cluster_labels = pipeline.fit_predict(features)

    df["cluster"] = cluster_labels

    print("\n5. Evaluating clustering...")

    transformed = pipeline[:-1].transform(features)

    sample_size = min(2000, len(transformed))

    silhouette = silhouette_score(
        transformed,
        cluster_labels,
        sample_size=sample_size if len(transformed) > sample_size else None,
        random_state=RANDOM_STATE
    )

    cluster_counts = {
        str(int(k)): int(v)
        for k, v in df["cluster"].value_counts().sort_index().items()
    }

    metrics = {
        "algorithm": "K-Means",
        "clusters": N_CLUSTERS,
        "random_state": RANDOM_STATE,
        "training_samples": int(len(df)),
        "features": list(features.columns),
        "silhouette_score": float(silhouette),
        "cluster_counts": cluster_counts
    }

    print("\n6. Saving model and results...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump({
        "pipeline": pipeline,
        "features": list(features.columns)
    }, MODEL_FILE)

    df.to_csv(RESULT_FILE, index=False)

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n" + "=" * 55)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 55)

    print("Algorithm:", metrics["algorithm"])
    print("Training samples:", metrics["training_samples"])
    print("Number of clusters:", metrics["clusters"])
    print("Silhouette score:", round(silhouette, 4))

    print("\nCluster distribution:")

    for cluster, count in cluster_counts.items():
        print(f"Cluster {cluster}: {count} planets")

    print("\nSaved files:")
    print(MODEL_FILE)
    print(RESULT_FILE)
    print(METRICS_FILE)


if __name__ == "__main__":
    main()


