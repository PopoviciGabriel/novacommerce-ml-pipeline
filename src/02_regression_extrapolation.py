from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import load_csv, save_metrics_json


def main() -> None:
    df2 = load_csv("novacommerce_valoare_reg.csv")

    # ==========================================================================
    # 1. REGRESIE & REGULARIZARE PE SEGMENTUL 2025 (SPLIT 80/20)
    # ==========================================================================
    df2_2025 = df2[df2["segment_an"] == "2025"].copy()
    coloane_numerice = [
        col
        for col in df2_2025.select_dtypes(include="number").columns
        if col != "valoare_totala_ron"
    ]
    print(f"Cele {len(coloane_numerice)} coloane numerice: {coloane_numerice}")

    X2 = df2_2025[coloane_numerice]
    y2 = df2_2025["valoare_totala_ron"]
    X2_train, X2_test, y2_train, y2_test = train_test_split(
        X2, y2, test_size=0.20, random_state=42
    )
    print(f"Dimensiuni 2025: Train={X2_train.shape}, Test={X2_test.shape}")

    corr = float(X2_train["suprafata_colet_dm2"].corr(X2_train["greutate_kg"]))
    print(f"Corelația Pearson (suprafata_colet_dm2 vs greutate_kg): {corr:.4f}")
    print("\n--- Număr de valori 0.0 în X2_train ---")
    print((X2_train == 0.0).sum())
    print(
        f"Valori 0.0 în target -> y2_train: {(y2_train == 0.0).sum()} | "
        f"y2_test: {(y2_test == 0.0).sum()}"
    )

    modele = {
        "LinearRegression": LinearRegression(),
        "Ridge(1.0)": Ridge(alpha=1.0),
        "Lasso(5.0)": Lasso(alpha=5.0, max_iter=5000, random_state=42),
        "Lasso(500.0)": Lasso(alpha=500.0, max_iter=5000, random_state=42),
        "ElasticNet(0.5)": ElasticNet(
            alpha=0.5, l1_ratio=0.5, max_iter=5000, random_state=42
        ),
    }

    reg_results: dict[str, dict[str, object]] = {}
    print("\n" + "=" * 80)
    for nume, reg in modele.items():
        pipe = make_pipeline(StandardScaler(), reg)
        pipe.fit(X2_train, y2_train)
        y_pred = pipe.predict(X2_test)

        mae = float(mean_absolute_error(y2_test, y_pred))
        rmse = float(root_mean_squared_error(y2_test, y_pred))
        raport = rmse / mae
        r2 = float(r2_score(y2_test, y_pred))
        mape = float(mean_absolute_percentage_error(y2_test, y_pred) * 100.0)
        coef = np.round(pipe[-1].coef_, 2).tolist()

        reg_results[nume] = {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "rmse_mae_ratio": round(raport, 3),
            "r2": round(r2, 4),
            "mape_pct": round(mape, 2),
            "coef": coef,
        }

        print(f"Model: {nume}")
        print(
            f"  MAE: {mae:.2f} | RMSE: {rmse:.2f} | RMSE/MAE: {raport:.3f} | "
            f"R2: {r2:.4f} | MAPE: {mape:.2f}%"
        )
        print(f"  Coeficienți: {coef}\n")

    # ==========================================================================
    # 2. EXTRAPOLARE PE SEGMENTUL 2026_VIITOR (RIDGE VS RANDOMFOREST)
    # ==========================================================================
    df2_2026 = df2[df2["segment_an"] == "2026_viitor"].copy()
    X2_2026 = df2_2026[coloane_numerice]
    y2_2026 = df2_2026["valoare_totala_ron"]

    modele_extrapolare = {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200, max_depth=10, n_jobs=-1, random_state=42
        ),
        "Ridge(alpha=1.0)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    }

    extrap_results: dict[str, dict[str, float]] = {}
    print("=== Extrapolare pe segment_an == '2026_viitor' ===")
    print(
        f"Target real 2026_viitor -> Max: {y2_2026.max():.2f} | "
        f"Mean: {y2_2026.mean():.2f}\n"
    )
    for nume, model in modele_extrapolare.items():
        model.fit(X2_train, y2_train)
        y_pred_2026 = model.predict(X2_2026)

        pred_max = float(y_pred_2026.max())
        pred_mean = float(y_pred_2026.mean())
        r2 = float(r2_score(y2_2026, y_pred_2026))
        mae = float(mean_absolute_error(y2_2026, y_pred_2026))

        extrap_results[nume] = {
            "pred_max": round(pred_max, 2),
            "pred_mean": round(pred_mean, 2),
            "r2": round(r2, 4),
            "mae": round(mae, 2),
        }
        print(f"=== {nume} (pe 2026_viitor) ===")
        print(f"  Pred Max  : {pred_max:.2f}")
        print(f"  Pred Mean : {pred_mean:.2f}")
        print(f"  R2        : {r2:.4f}")
        print(f"  MAE       : {mae:.2f}\n")

    print("=== TABEL MARKDOWN (Extrapolare 2026_viitor — copiază în README.md) ===")
    print("| Model | Pred Max | Pred Mean | R2 (2026_viitor) | MAE (2026_viitor) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for nume, res in extrap_results.items():
        print(
            f"| {nume} | {res['pred_max']:.2f} | {res['pred_mean']:.2f} | "
            f"{res['r2']:.4f} | {res['mae']:.2f} |"
        )

    save_metrics_json(
        "regression",
        {
            "corr_suprafata_greutate": round(corr, 4),
            "zero_target_train": int((y2_train == 0.0).sum()),
            "zero_target_test": int((y2_test == 0.0).sum()),
            "models_2025": reg_results,
            "target_2026_true": {
                "max": round(float(y2_2026.max()), 2),
                "mean": round(float(y2_2026.mean()), 2),
            },
            "extrapolation_2026": extrap_results,
        },
    )


if __name__ == "__main__":
    main()