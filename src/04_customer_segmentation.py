from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_squared_error, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import FIGURES_DIR, ensure_directories, load_csv, save_metrics_json


def save_elbow_figure(
    k_values: list[int],
    inertias: list[float],
    silhouettes: list[float | None],
) -> None:
    """Save K-Means Elbow (Inertia) and Silhouette plot without GUI blocking."""
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(k_values, inertias, marker="o", linewidth=2, color="#1f77b4")
    axes[0].set_title("K-Means Elbow Method (Inertia)")
    axes[0].set_xlabel("Număr clustere (K)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_xticks(k_values)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    valid_k = [k for k, s in zip(k_values, silhouettes) if s is not None]
    valid_s = [s for s in silhouettes if s is not None]
    axes[1].plot(valid_k, valid_s, marker="s", linewidth=2, color="#d62728")
    axes[1].set_title("Silhouette Score vs K")
    axes[1].set_xlabel("Număr clustere (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(valid_k)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "kmeans_elbow.png", bbox_inches="tight", dpi=300)
    plt.close("all")


def main() -> None:
    ensure_directories()
    df4 = load_csv("novacommerce_clienti_segmente.csv")

    # ==========================================================================
    # 1. K-MEANS PE DATE BRUTE (NESCALATE) VS CURATATE + SCALATE
    # ==========================================================================
    print("Coloane în df4:", df4.columns.tolist())
    kmeans_brut = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)
    etichete_brute = kmeans_brut.fit_predict(df4)

    raw_counts = pd.Series(etichete_brute).value_counts().sort_index().to_dict()
    print("\n=== Rezultate KMeans pe df4 BRUT (nescalat) ===")
    print(f"Distribuția pe clustere: {raw_counts}")
    print(f"Inertia brută: {kmeans_brut.inertia_:.2f}")

    # Eliminare outlier extrem după regulă de domeniu (venit_lunar_ron > 50000)
    X4 = df4[df4["venit_lunar_ron"] <= 50000].copy()
    print(f"\nRânduri înainte: {len(df4)} | După eliminarea outlier-ului: {len(X4)}")

    scaler_km = StandardScaler()
    X4_scaled = scaler_km.fit_transform(X4)

    k_values: list[int] = []
    inertias: list[float] = []
    silhouettes: list[float | None] = []
    k_metrics: list[dict[str, object]] = []

    print("\n=== Evaluare K = 1..6 (StandardScaler) ===")
    for k in range(1, 7):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X4_scaled)
        sil = float(silhouette_score(X4_scaled, labels)) if k >= 2 else None

        k_values.append(k)
        inertias.append(float(km.inertia_))
        silhouettes.append(sil)
        k_metrics.append(
            {
                "k": k,
                "inertia": round(float(km.inertia_), 2),
                "silhouette": round(sil, 4) if sil is not None else None,
                "n_iter": int(km.n_iter_),
            }
        )
        sil_str = f"{sil:.4f}" if sil is not None else "   nan"
        print(
            f"  K={k} | Inertia: {km.inertia_:8.2f} | "
            f"Silhouette: {sil_str} | n_iter_: {km.n_iter_}"
        )

    save_elbow_figure(k_values, inertias, silhouettes)
    print(f"\nGrafic salvat în: {FIGURES_DIR / 'kmeans_elbow.png'}")

    pipe_km3 = make_pipeline(
        StandardScaler(),
        KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42),
    )
    labels_k3 = pipe_km3.fit_predict(X4)
    clean_counts = pd.Series(labels_k3).value_counts().sort_index().to_dict()
    print(f"\n=== Distribuția pe clustere (K=3, date curate + scalate) ===\n{clean_counts}")

    centroizi_scalati = pipe_km3.named_steps["kmeans"].cluster_centers_
    centroizi_reali = pipe_km3.named_steps["standardscaler"].inverse_transform(
        centroizi_scalati
    )
    df_centroizi = pd.DataFrame(centroizi_reali, columns=X4.columns)
    df_centroizi.index.name = "Cluster"
    print("\n=== Centroizii reali (unități originale) pentru K=3 ===")
    print(df_centroizi.round(2))

    # ==========================================================================
    # 2. PCA CU PREVENTIE STRICTĂ DE TEST LEAKAGE (FIT DOAR PE X4_TRAIN)
    # ==========================================================================
    X4_train, X4_test = train_test_split(X4, test_size=0.20, random_state=42)

    pca_raw = PCA(n_components=2, random_state=42)
    pca_raw.fit(X4_train)
    print("\n=== PCA(2) NESCALAT (fit pe X4_train) ===")
    print(
        f"EVR: {np.round(pca_raw.explained_variance_ratio_, 4)} "
        f"(Total: {pca_raw.explained_variance_ratio_.sum():.4f})"
    )
    ponderi_raw = pd.Series(pca_raw.components_[0], index=X4.columns)
    print("Top ponderi components_[0]:")
    print(ponderi_raw.reindex(ponderi_raw.abs().sort_values(ascending=False).index).round(4))

    # Pipeline garantează că atât StandardScaler cât și PCA fac fit exclusiv pe X4_train
    pipe_pca2 = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=2, random_state=42)),
        ]
    )
    pipe_pca2.fit(X4_train)
    pca2_step = pipe_pca2.named_steps["pca"]
    print("\n=== StandardScaler + PCA(2) (Pipeline fit strict pe X4_train) ===")
    print(
        f"EVR: {np.round(pca2_step.explained_variance_ratio_, 4)} "
        f"(Total: {pca2_step.explained_variance_ratio_.sum():.4f})"
    )
    ponderi_scaled = pd.Series(pca2_step.components_[0], index=X4.columns)
    print("Top ponderi components_[0]:")
    print(
        ponderi_scaled.reindex(
            ponderi_scaled.abs().sort_values(ascending=False).index
        ).round(4)
    )

    pipe_pca95 = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, svd_solver="full", random_state=42)),
        ]
    )
    pipe_pca95.fit(X4_train)

    # Transform strict pe X4_test folosind scaler-ul și PCA-ul antrenate pe X4_train
    X4_test_scaled = pipe_pca95.named_steps["scaler"].transform(X4_test)
    X4_test_proj = pipe_pca95.named_steps["pca"].transform(X4_test_scaled)
    X4_test_reconstructed = pipe_pca95.named_steps["pca"].inverse_transform(X4_test_proj)
    mse_reconstructie = float(mean_squared_error(X4_test_scaled, X4_test_reconstructed))

    pca95_step = pipe_pca95.named_steps["pca"]
    print("\n=== PCA (95% varianță) fit pe X4_train -> evaluat pe X4_test ===")
    print(
        f"Componente reținute: {pca95_step.n_components_} din {X4.shape[1]} coloane"
    )
    print(f"EVR per componentă: {np.round(pca95_step.explained_variance_ratio_, 4)}")
    print(f"MSE reconstrucție pe X4_test (scalat): {mse_reconstructie:.4f}")

    print("\n=== TABEL MARKDOWN (K-Means & PCA — copiază în README.md) ===")
    print("| K | Inertia | Silhouette | n_iter |")
    print("| :---: | :---: | :---: | :---: |")
    for row in k_metrics:
        sil_txt = f"{row['silhouette']:.4f}" if row["silhouette"] is not None else "N/A"
        print(f"| {row['k']} | {row['inertia']:.2f} | {sil_txt} | {row['n_iter']} |")

    save_metrics_json(
        "segmentation",
        {
            "rows_raw": int(len(df4)),
            "rows_clean": int(len(X4)),
            "kmeans_raw_k3_inertia": round(float(kmeans_brut.inertia_), 2),
            "kmeans_raw_k3_counts": {str(k): int(v) for k, v in raw_counts.items()},
            "kmeans_clean_k_eval": k_metrics,
            "kmeans_clean_k3_counts": {str(k): int(v) for k, v in clean_counts.items()},
            "pca_raw_evr": np.round(pca_raw.explained_variance_ratio_, 4).tolist(),
            "pca_scaled_2_evr": np.round(pca2_step.explained_variance_ratio_, 4).tolist(),
            "pca_95_n_components": int(pca95_step.n_components_),
            "pca_95_evr": np.round(pca95_step.explained_variance_ratio_, 4).tolist(),
            "pca_95_test_reconstruction_mse": round(mse_reconstructie, 4),
        },
    )


if __name__ == "__main__":
    main()