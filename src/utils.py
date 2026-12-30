from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    TargetEncoder,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

FRAUD_DROP_COLS = [
    "frauda",
    "coloana_goala",
    "id_comanda",
    "status_final_procesare",
]
FRAUD_CAT_COLS = ["oras_livrare", "plan_abonament", "cod_postal_zona"]


def ensure_directories() -> None:
    """Create output and model directories if they do not exist."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(filename: str) -> pd.DataFrame:
    """Load a CSV dataset from the data/ directory."""
    csv_path = DATA_DIR / filename
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Fișierul '{csv_path}' nu a fost găsit. "
            f"Mută CSV-urile NovaCommerce în folderul '{DATA_DIR}'."
        )
    return pd.read_csv(csv_path)


def prepare_fraud_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Clean text columns and drop ID, empty, and target-leakage columns."""
    df_clean = df.copy()
    df_clean["oras_livrare"] = (
        df_clean["oras_livrare"].astype("string").str.strip().str.lower()
    )
    y = df_clean["frauda"].astype(int)
    X = df_clean.drop(columns=FRAUD_DROP_COLS)
    return df_clean, X, y


def split_stratified_60_20_20(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split dataset into stratified 60% train / 20% validation / 20% test."""
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=random_state, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_fraud_preprocessor(
    cols_num: list[str],
    include_leakage: bool = False,
) -> ColumnTransformer:
    """Build a fresh ColumnTransformer without mutating shared column lists."""
    ohe_cols = ["oras_livrare"]
    if include_leakage:
        ohe_cols.append("status_final_procesare")

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("scaler", RobustScaler()),
                    ]
                ),
                list(cols_num),
            ),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ohe_cols,
            ),
            (
                "ord",
                OrdinalEncoder(
                    categories=[["Basic", "Pro", "Max"]],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
                ["plan_abonament"],
            ),
            (
                "te",
                TargetEncoder(random_state=42),
                ["cod_postal_zona"],
            ),
        ],
        remainder="drop",
    )


def evaluate_binary_classifier(
    name: str,
    y_true: pd.Series,
    y_proba: Any,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Print and return binary classification metrics at a given threshold."""
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }
    cm = confusion_matrix(y_true, y_pred)

    print(f"[{name} | prag={threshold:.2f}]")
    print(
        f"  Accuracy:  {metrics['accuracy']:.4f} | "
        f"ROC-AUC: {metrics['roc_auc']:.4f} | "
        f"PR-AUC: {metrics['pr_auc']:.4f}"
    )
    print(
        f"  Precision: {metrics['precision']:.4f} | "
        f"Recall:  {metrics['recall']:.4f} | "
        f"F1 (bin): {metrics['f1']:.4f}"
    )
    print(
        f"  F1-Macro:  {metrics['f1_macro']:.4f} | "
        f"F1-Weighted: {metrics['f1_weighted']:.4f}"
    )
    print("  Confusion Matrix:")
    print(f"    TN={cm[0, 0]} | FP={cm[0, 1]}")
    print(f"    FN={cm[1, 0]} | TP={cm[1, 1]}")
    return metrics


def save_metrics_json(stem: str, payload: dict[str, Any]) -> Path:
    """Save real run metrics to outputs/metrics_<stem>.json for README verification."""
    ensure_directories()
    out_path = OUTPUTS_DIR / f"metrics_{stem}.json"
    out_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_path