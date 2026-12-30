from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils import load_csv, save_metrics_json


def evaluate_cv_detailed(
    name: str,
    cv: TimeSeriesSplit | KFold,
    model,
    X: pd.DataFrame,
    y: pd.Series,
    date_col: pd.Series,
) -> dict[str, object]:
    print(f"=== {name} ===")
    mae_folds: list[float] = []
    fold_details: list[dict[str, object]] = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X), start=1):
        m = clone(model)
        m.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = m.predict(X.iloc[val_idx])

        mae = float(mean_absolute_error(y.iloc[val_idx], preds))
        mae_folds.append(mae)

        tr_min, tr_max = date_col.iloc[train_idx].min(), date_col.iloc[train_idx].max()
        va_min, va_max = date_col.iloc[val_idx].min(), date_col.iloc[val_idx].max()

        if isinstance(cv, TimeSeriesSplit):
            gap_rows = int(val_idx[0] - train_idx[-1] - 1)
            gap_days = int((va_min - tr_max).days)
            gap_info = f"Gap: {gap_rows} rânduri ({gap_days} zile între tr_max și va_min)"
        else:
            gap_rows = None
            gap_days = None
            gap_info = "Gap: N/A (amestecat aleator -> temporal leakage)"

        print(f"  Fold {fold} | MAE: {mae:.4f} | {gap_info}")
        print(
            f"    Train: [{tr_min.strftime('%Y-%m-%d')} -> "
            f"{tr_max.strftime('%Y-%m-%d')}] (n={len(train_idx)})"
        )
        print(
            f"    Val:   [{va_min.strftime('%Y-%m-%d')} -> "
            f"{va_max.strftime('%Y-%m-%d')}] (n={len(val_idx)})"
        )
        fold_details.append(
            {
                "fold": fold,
                "mae": round(mae, 4),
                "gap_rows": gap_rows,
                "gap_days": gap_days,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
            }
        )

    mae_mean = float(np.mean(mae_folds))
    mae_std = float(np.std(mae_folds))
    print(f"  -> REZUMAT: MAE Mediu = {mae_mean:.4f} ± {mae_std:.4f}\n")

    return {
        "mae_mean": round(mae_mean, 4),
        "mae_std": round(mae_std, 4),
        "folds": fold_details,
    }


def main() -> None:
    df3 = load_csv("novacommerce_vanzari_zilnice.csv")
    df3["data"] = pd.to_datetime(df3["data"])
    df3 = df3.sort_values("data").reset_index(drop=True)

    # Anti-leakage temporal: media mobilă folosește strict trecutul (shift(1)),
    # iar target-ul este orizontul +5 zile (shift(-5)).
    df3["ma7"] = df3["vanzari_ron"].shift(1).rolling(7).mean()
    df3["y_h5"] = df3["vanzari_ron"].shift(-5)
    df3 = df3.dropna().reset_index(drop=True)

    X3 = df3.drop(columns=["data", "y_h5"])
    y3 = df3["y_h5"]
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))

    tscv_expanding = TimeSeriesSplit(
        n_splits=4, test_size=25, gap=5, max_train_size=None
    )
    tscv_sliding = TimeSeriesSplit(
        n_splits=4, test_size=25, gap=5, max_train_size=60
    )
    kfold_leak = KFold(n_splits=4, shuffle=True, random_state=42)

    res_exp = evaluate_cv_detailed(
        "TimeSeriesSplit (expanding window, gap=5)",
        tscv_expanding,
        model,
        X3,
        y3,
        df3["data"],
    )
    res_sld = evaluate_cv_detailed(
        "TimeSeriesSplit (sliding window, max_train=60, gap=5)",
        tscv_sliding,
        model,
        X3,
        y3,
        df3["data"],
    )
    res_kf = evaluate_cv_detailed(
        "KFold (shuffle=True — capcană temporal leakage)",
        kfold_leak,
        model,
        X3,
        y3,
        df3["data"],
    )

    print("=== TABEL MARKDOWN (TimeSeriesSplit — copiază în README.md) ===")
    print("| Strategie CV | MAE Mediu | Std Dev | Anti-Leakage |")
    print("| :--- | :---: | :---: | :---: |")
    print(
        f"| TimeSeriesSplit (expanding, gap=5) | {res_exp['mae_mean']:.4f} | "
        f"{res_exp['mae_std']:.4f} | Da |"
    )
    print(
        f"| TimeSeriesSplit (sliding max_train=60, gap=5) | {res_sld['mae_mean']:.4f} | "
        f"{res_sld['mae_std']:.4f} | Da |"
    )
    print(
        f"| KFold (shuffle=True) | {res_kf['mae_mean']:.4f} | "
        f"{res_kf['mae_std']:.4f} | Nu (leakage) |"
    )

    save_metrics_json(
        "timeseries",
        {
            "rows_after_lag_dropna": int(len(df3)),
            "expanding_window": res_exp,
            "sliding_window_60": res_sld,
            "kfold_shuffle_leakage": res_kf,
        },
    )


if __name__ == "__main__":
    main()