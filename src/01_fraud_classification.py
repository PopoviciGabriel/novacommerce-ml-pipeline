from __future__ import annotations

import joblib
import numpy as np
import optuna
import pandas as pd
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from matplotlib import pyplot as plt
from optuna.samplers import TPESampler
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from utils import (
    FIGURES_DIR,
    FRAUD_CAT_COLS,
    MODELS_DIR,
    build_fraud_preprocessor,
    ensure_directories,
    evaluate_binary_classifier,
    load_csv,
    prepare_fraud_dataset,
    save_metrics_json,
    split_stratified_60_20_20,
)


def evaluate_decision_tree(
    name: str,
    pipe: Pipeline,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
) -> dict[str, float]:
    clf = pipe.named_steps["clf"]
    depth = int(clf.get_depth())
    leaves = int(clf.get_n_leaves())

    proba_tr = pipe.predict_proba(X_tr)[:, 1]
    f1_tr = float(f1_score(y_tr, pipe.predict(X_tr), zero_division=0))
    auc_tr = float(roc_auc_score(y_tr, proba_tr))

    proba_va = pipe.predict_proba(X_va)[:, 1]
    pred_va = pipe.predict(X_va)
    prec_va = float(precision_score(y_va, pred_va, zero_division=0))
    rec_va = float(recall_score(y_va, pred_va, zero_division=0))
    f1_va = float(f1_score(y_va, pred_va, zero_division=0))
    auc_va = float(roc_auc_score(y_va, proba_va))
    pr_va = float(average_precision_score(y_va, proba_va))

    print(f"=== {name} (Depth: {depth} | Leaves: {leaves}) ===")
    print(f"  TRAIN -> F1: {f1_tr:.4f} | ROC-AUC: {auc_tr:.4f}")
    print(
        f"  VAL   -> Precision: {prec_va:.4f} | Recall: {rec_va:.4f} | "
        f"F1: {f1_va:.4f} | ROC-AUC: {auc_va:.4f} | PR-AUC: {pr_va:.4f}\n"
    )
    return {
        "depth": depth,
        "leaves": leaves,
        "train_f1": f1_tr,
        "val_f1": f1_va,
        "val_roc_auc": auc_va,
        "val_pr_auc": pr_va,
    }


def main() -> None:
    ensure_directories()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # ==========================================================================
    # 1. CURATARE, DIAGNOSTIC NaN/OUTLIERI, SPLIT 60/20/20 & COLUMNTRANSFORMER
    # ==========================================================================
    df1 = load_csv("novacommerce_comenzi.csv")

    print("=== Valori lipsă (NaN) ===")
    print(df1.isna().sum())
    print("\n--- Statistici în 'valoare_cos_ron' ---")
    print(df1["valoare_cos_ron"].describe())
    print(f"Top 5 minime: {df1['valoare_cos_ron'].nsmallest(5).values}")
    print(f"Top 5 maxime: {df1['valoare_cos_ron'].nlargest(5).values}")
    print("\n--- Valori unice în 'oras_livrare' (înainte de curățare) ---")
    print(df1["oras_livrare"].value_counts(dropna=False))

    cols_test = ["varsta_client", "valoare_cos_ron", "coloana_goala"]
    X_tmp = df1[cols_test]
    print(f"\nTest SimpleImputer shape inițial: {X_tmp.shape}")
    imputer_test = SimpleImputer(strategy="median")
    X_imputed = imputer_test.fit_transform(X_tmp)
    print(f"Test SimpleImputer shape final (după omiterea coloanei goale): {X_imputed.shape}")

    df1_clean, X, y = prepare_fraud_dataset(df1)
    fraud_rate = float(y.mean() * 100.0)
    print("\n--- Valori unice în 'oras_livrare' (după curățare) ---")
    print(df1_clean["oras_livrare"].value_counts(dropna=False))
    print(f"Shape X: {X.shape}; Shape y: {y.shape}; Rată fraudă reală: {fraud_rate:.2f}%")

    X_train, X_val, X_test, y_train, y_val, y_test = split_stratified_60_20_20(
        X, y, random_state=42
    )
    print(
        f"Dimensiuni split 60/20/20: Train={X_train.shape}, "
        f"Val={X_val.shape}, Test={X_test.shape}"
    )

    col_val = X_train[["valoare_cos_ron"]].dropna()
    scalers = {
        "MinMaxScaler": MinMaxScaler(),
        "StandardScaler": StandardScaler(),
        "RobustScaler": RobustScaler(),
    }
    comparatie = pd.DataFrame({"Original": col_val["valoare_cos_ron"]})
    for nume, scaler in scalers.items():
        comparatie[nume] = scaler.fit_transform(col_val).ravel()
    print("\n--- Comparație Scalere pe 'valoare_cos_ron' (strict pe X_train) ---")
    print(comparatie.describe().round(3))

    cols_num = [col for col in X_train.columns if col not in FRAUD_CAT_COLS]
    ct = build_fraud_preprocessor(cols_num, include_leakage=False)
    X_train_processed = ct.fit_transform(X_train, y_train)
    print(f"\nShape după ColumnTransformer: {X_train_processed.shape}")
    print(f"Feature names generate: {ct.get_feature_names_out()}")

    # ==========================================================================
    # 2. MODELE LINIARE & VERIFICARE TARGET LEAKAGE
    # ==========================================================================
    metrics_summary: dict[str, object] = {
        "dataset_rows": int(len(df1)),
        "fraud_rate_pct": round(fraud_rate, 4),
        "val_models": {},
        "test_models": {},
    }

    pipe_lr = Pipeline(
        [
            ("ct", clone(ct)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipe_lr.fit(X_train, y_train)
    proba_val_lr = pipe_lr.predict_proba(X_val)[:, 1]
    lr_50 = evaluate_binary_classifier("LR Standard", y_val, proba_val_lr, threshold=0.50)
    lr_30 = evaluate_binary_classifier("LR Standard", y_val, proba_val_lr, threshold=0.30)

    pipe_lr_bal = Pipeline(
        [
            ("ct", clone(ct)),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=42
                ),
            ),
        ]
    )
    pipe_lr_bal.fit(X_train, y_train)
    proba_val_lr_bal = pipe_lr_bal.predict_proba(X_val)[:, 1]
    lr_bal = evaluate_binary_classifier(
        "LR Balanced", y_val, proba_val_lr_bal, threshold=0.50
    )

    # Test separat (diagnostic) cu target leakage — NU se păstrează în pipeline-ul final
    col_leak = "status_final_procesare"
    X_train_leak = X_train.copy()
    X_train_leak[col_leak] = df1_clean.loc[X_train.index, col_leak]
    X_val_leak = X_val.copy()
    X_val_leak[col_leak] = df1_clean.loc[X_val.index, col_leak]

    ct_leak = build_fraud_preprocessor(cols_num, include_leakage=True)
    pipe_leak = Pipeline(
        [
            ("ct", ct_leak),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipe_leak.fit(X_train_leak, y_train)
    proba_val_leak = pipe_leak.predict_proba(X_val_leak)[:, 1]
    lr_leak = evaluate_binary_classifier(
        "DIAGNOSTIC LR CU LEAKAGE (status_final_procesare)",
        y_val,
        proba_val_leak,
        threshold=0.50,
    )

    # ==========================================================================
    # 3. DECISION TREE, RANDOM FOREST & GRADIENT BOOSTING
    # ==========================================================================
    pipe_dt_over = Pipeline(
        [
            ("ct", clone(ct)),
            ("clf", DecisionTreeClassifier(max_depth=None, random_state=42)),
        ]
    )
    pipe_dt_over.fit(X_train, y_train)
    dt_over = evaluate_decision_tree(
        "DecisionTree (max_depth=None)", pipe_dt_over, X_train, y_train, X_val, y_val
    )

    pipe_dt_pruned = Pipeline(
        [
            ("ct", clone(ct)),
            (
                "clf",
                DecisionTreeClassifier(
                    criterion="gini", max_depth=4, min_samples_leaf=10, random_state=42
                ),
            ),
        ]
    )
    pipe_dt_pruned.fit(X_train, y_train)
    dt_pruned = evaluate_decision_tree(
        "DecisionTree (max_depth=4, min_samples_leaf=10)",
        pipe_dt_pruned,
        X_train,
        y_train,
        X_val,
        y_val,
    )

    pipe_dt_ccp = Pipeline(
        [
            ("ct", clone(ct)),
            ("clf", DecisionTreeClassifier(ccp_alpha=0.10, random_state=42)),
        ]
    )
    pipe_dt_ccp.fit(X_train, y_train)
    dt_ccp = evaluate_decision_tree(
        "DecisionTree (ccp_alpha=0.10)", pipe_dt_ccp, X_train, y_train, X_val, y_val
    )

    pipe_rf = Pipeline(
        [
            ("ct", clone(ct)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    class_weight="balanced",
                    oob_score=True,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    pipe_rf.fit(X_train, y_train)

    proba_train_rf = pipe_rf.predict_proba(X_train)[:, 1]
    train_roc_rf = float(roc_auc_score(y_train, proba_train_rf))
    oob_acc_rf = float(pipe_rf.named_steps["clf"].oob_score_)
    print("--- RandomForestClassifier (max_depth=8) ---")
    print(f"Train ROC-AUC : {train_roc_rf:.4f}")
    print(f"OOB Accuracy  : {oob_acc_rf:.4f}")

    proba_val_rf = pipe_rf.predict_proba(X_val)[:, 1]
    rf_val = evaluate_binary_classifier("RandomForest (Val)", y_val, proba_val_rf, 0.50)

    perm_imp = permutation_importance(
        pipe_rf,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=10,
        n_jobs=-1,
        random_state=42,
    )
    indici_top4 = np.argsort(perm_imp.importances_mean)[::-1][:4]
    print("\n=== Top 4 Features (Permutation Importance pe Val | PR-AUC) ===")
    top4_perm = []
    for idx in indici_top4:
        nume_col = str(X_val.columns[idx])
        media = float(perm_imp.importances_mean[idx])
        std = float(perm_imp.importances_std[idx])
        top4_perm.append({"feature": nume_col, "mean_drop": media, "std": std})
        print(f"  {nume_col:25s} -> scădere medie PR-AUC: {media:.4f} (+/- {std:.4f})")

    proba_test_rf = pipe_rf.predict_proba(X_test)[:, 1]
    rf_test = evaluate_binary_classifier(
        "RandomForest (Test)", y_test, proba_test_rf, 0.50
    )

    # Gradient Boosting (anti-leakage: eval_set strict pe X_val, X_test nefolosit)
    ct_boost = clone(ct)
    X_tr_proc = ct_boost.fit_transform(X_train, y_train)
    X_va_proc = ct_boost.transform(X_val)

    xgb = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        early_stopping_rounds=20,
        random_state=42,
    )
    xgb.fit(X_tr_proc, y_train, eval_set=[(X_va_proc, y_val)], verbose=False)
    proba_val_xgb = xgb.predict_proba(X_va_proc)[:, 1]
    print(f"\nXGBoost s-a oprit la iterația (best_iteration): {xgb.best_iteration}")
    xgb_val = evaluate_binary_classifier("XGBoost (Val)", y_val, proba_val_xgb, 0.50)

    lgbm = LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=10,
        importance_type="gain",
        random_state=42,
        verbose=-1,
    )
    lgbm.fit(X_tr_proc, y_train)
    proba_val_lgbm = lgbm.predict_proba(X_va_proc)[:, 1]
    feature_names_boost = ct_boost.get_feature_names_out()
    lgbm_imp = pd.Series(
        lgbm.feature_importances_, index=feature_names_boost
    ).sort_values(ascending=False)
    print("\n=== Top 5 Features LightGBM (importance_type='gain') ===")
    print(lgbm_imp.head(5).round(2))
    lgbm_val = evaluate_binary_classifier("LightGBM (Val)", y_val, proba_val_lgbm, 0.50)

    # CatBoost pe date brute X_train (NaN numeric păstrat nativ)
    X_train_cb = X_train.copy()
    X_val_cb = X_val.copy()
    for col in FRAUD_CAT_COLS:
        X_train_cb[col] = X_train_cb[col].fillna("Lipsa").astype(str)
        X_val_cb[col] = X_val_cb[col].fillna("Lipsa").astype(str)

    cb = CatBoostClassifier(
        iterations=300,
        learning_rate=0.06,
        depth=6,
        cat_features=FRAUD_CAT_COLS,
        verbose=0,
        allow_writing_files=False,
        random_seed=42,
    )
    cb.fit(X_train_cb, y_train)
    proba_val_cb = cb.predict_proba(X_val_cb)[:, 1]
    cb_val = evaluate_binary_classifier("CatBoost (Val)", y_val, proba_val_cb, 0.50)

    # ==========================================================================
    # 4. STRATIFIEDKFOLD, OOF, RANDOMIZEDSEARCHCV & OPTUNA (STRICT PE X_TRAIN)
    # ==========================================================================
    model_cv = Pipeline(
        [
            ("ct", clone(ct)),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_leaf=5,
                    max_features="sqrt",
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring_dict = {"pr": "average_precision", "roc": "roc_auc", "f1": "f1"}
    cv_res = cross_validate(
        model_cv,
        X_train,
        y_train,
        cv=skf,
        scoring=scoring_dict,
        return_train_score=True,
        n_jobs=-1,
    )
    print("\n=== cross_validate (StratifiedKFold=5 pe X_train) ===")
    for metric in ["pr", "roc", "f1"]:
        tr_m, tr_s = cv_res[f"train_{metric}"].mean(), cv_res[f"train_{metric}"].std()
        va_m, va_s = cv_res[f"test_{metric}"].mean(), cv_res[f"test_{metric}"].std()
        print(
            f"  {metric.upper():3s} -> Train: {tr_m:.4f} (+/- {tr_s:.4f}) | "
            f"Val (CV): {va_m:.4f} (+/- {va_s:.4f})"
        )

    oof_proba = np.zeros(len(X_train))
    oof_pred = np.zeros(len(X_train), dtype=int)
    for idx_tr, idx_va in skf.split(X_train, y_train):
        X_tr_f, y_tr_f = X_train.iloc[idx_tr], y_train.iloc[idx_tr]
        X_va_f = X_train.iloc[idx_va]
        pipe_fold = clone(model_cv)
        pipe_fold.fit(X_tr_f, y_tr_f)
        oof_proba[idx_va] = pipe_fold.predict_proba(X_va_f)[:, 1]
        oof_pred[idx_va] = pipe_fold.predict(X_va_f)

    oof_pr = float(average_precision_score(y_train, oof_proba))
    oof_roc = float(roc_auc_score(y_train, oof_proba))
    oof_f1 = float(f1_score(y_train, oof_pred, zero_division=0))
    print("\n=== Scoruri globale OOF (Out-Of-Fold) ===")
    print(f"  OOF PR-AUC: {oof_pr:.4f} | OOF ROC-AUC: {oof_roc:.4f} | OOF F1: {oof_f1:.4f}")

    # Demonstrație capcană KFold(shuffle=False) pe target sortat
    y_train_sorted = y_train.sort_values()
    X_train_sorted = X_train.loc[y_train_sorted.index]
    kf_unshuffled = KFold(n_splits=5, shuffle=False)
    print("\n=== Capcană KFold(5, shuffle=False) pe y_train sortat ===")
    for fold, (idx_tr, idx_va) in enumerate(kf_unshuffled.split(X_train_sorted)):
        y_tr_f = y_train_sorted.iloc[idx_tr]
        y_va_f = y_train_sorted.iloc[idx_va]
        print(
            f"  Fold {fold}: Train clase={dict(y_tr_f.value_counts())} | "
            f"Val clase={dict(y_va_f.value_counts())}"
        )

    # RandomizedSearchCV pe LogisticRegression balanced
    pipe_rs = Pipeline(
        [
            ("ct", clone(ct)),
            ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
        ]
    )
    param_dist = {
        "clf__C": loguniform(1e-3, 100),
        "clf__max_iter": randint(400, 1500),
    }
    rs_cv = RandomizedSearchCV(
        estimator=pipe_rs,
        param_distributions=param_dist,
        n_iter=30,
        cv=skf,
        scoring="average_precision",
        return_train_score=True,
        n_jobs=-1,
        random_state=42,
    )
    rs_cv.fit(X_train, y_train)
    print(f"\nRandomizedSearchCV best_params: {rs_cv.best_params_}")
    print(f"RandomizedSearchCV best CV PR-AUC: {rs_cv.best_score_:.4f}")

    best_lr = rs_cv.best_estimator_
    prob_test_rs = best_lr.predict_proba(X_test)[:, 1]
    rs_test = evaluate_binary_classifier(
        "LR Balanced RandomizedSearch (Test)", y_test, prob_test_rs, 0.50
    )

    best_lr_path = MODELS_DIR / "novacommerce_best.joblib"
    joblib.dump(best_lr, best_lr_path)
    reloaded_lr = joblib.load(best_lr_path)
    prob_reloaded = reloaded_lr.predict_proba(X_test)[:, 1]
    reload_exact = bool(np.allclose(prob_test_rs, prob_reloaded))
    print(
        f"Verificare reîncărcare '{best_lr_path.name}': "
        f"PR-AUC={average_precision_score(y_test, prob_reloaded):.4f} | "
        f"Identic 100%: {reload_exact}"
    )

    # Optuna pe LGBMClassifier (CV strict pe X_train)
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        }
        model_opt = Pipeline(
            [
                ("ct", clone(ct)),
                (
                    "clf",
                    LGBMClassifier(
                        **params,
                        class_weight="balanced",
                        random_state=42,
                        verbose=-1,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        return float(
            cross_val_score(
                model_opt, X_train, y_train, cv=skf, scoring="average_precision"
            ).mean()
        )

    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))
    study.optimize(objective, n_trials=25)
    print(f"\nOptuna LGBM best CV PR-AUC: {study.best_value:.4f}")
    print(f"Optuna LGBM best_params: {study.best_params}")

    pipe_lgbm_opt = Pipeline(
        [
            ("ct", clone(ct)),
            (
                "clf",
                LGBMClassifier(
                    **study.best_params,
                    class_weight="balanced",
                    random_state=42,
                    verbose=-1,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe_lgbm_opt.fit(X_train, y_train)
    prob_val_opt = pipe_lgbm_opt.predict_proba(X_val)[:, 1]
    opt_val = evaluate_binary_classifier(
        "LGBM Optuna (Val)", y_val, prob_val_opt, 0.50
    )
    prob_test_opt = pipe_lgbm_opt.predict_proba(X_test)[:, 1]
    opt_test = evaluate_binary_classifier(
        "LGBM Optuna (Test)", y_test, prob_test_opt, 0.50
    )
    joblib.dump(pipe_lgbm_opt, MODELS_DIR / "lgbm_optuna_best.joblib")

    # ==========================================================================
    # 5. EXPLICABILITATE SHAP (TreeExplainer pe RandomForest -> X_test transformat)
    # ==========================================================================
    X_te_proc = pipe_rf[0].transform(X_test)
    feature_names_rf = pipe_rf[0].get_feature_names_out()
    X_te_df = pd.DataFrame(X_te_proc, columns=feature_names_rf)

    explainer = shap.TreeExplainer(pipe_rf[-1])
    sv = explainer(X_te_df)
    sv_pos = sv[:, :, 1] if sv.values.ndim == 3 else sv

    additivity_ok = bool(
        np.allclose(sv_pos.base_values + sv_pos.values.sum(axis=1), proba_test_rf)
    )
    print(f"\nSHAP aditivitate verificată (base + sum(phi) == proba_test): {additivity_ok}")

    plt.close("all")
    plt.figure(figsize=(12, 8))
    shap.plots.waterfall(sv_pos[0], show=False)
    plt.savefig(FIGURES_DIR / "shap_waterfall.png", bbox_inches="tight", dpi=300)
    plt.close("all")

    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(sv_pos, show=False)
    plt.savefig(FIGURES_DIR / "shap_beeswarm.png", bbox_inches="tight", dpi=300)
    plt.close("all")

    plt.figure(figsize=(10, 6))
    shap.plots.bar(sv_pos, show=False)
    plt.savefig(FIGURES_DIR / "shap_bar.png", bbox_inches="tight", dpi=300)
    plt.close("all")
    print(f"Figuri SHAP salvate în: {FIGURES_DIR}")

    # ==========================================================================
    # 6. REZUMAT MARKDOWN PENTRU README + SALVARE JSON
    # ==========================================================================
    val_rows = [
        ("LogisticRegression (prag 0.50)", lr_50["roc_auc"], lr_50["pr_auc"], lr_50["f1"]),
        ("LogisticRegression (prag 0.30)", lr_30["roc_auc"], lr_30["pr_auc"], lr_30["f1"]),
        ("LogisticRegression (balanced)", lr_bal["roc_auc"], lr_bal["pr_auc"], lr_bal["f1"]),
        ("DecisionTree (max_depth=None)", dt_over["val_roc_auc"], dt_over["val_pr_auc"], dt_over["val_f1"]),
        ("DecisionTree (max_depth=4)", dt_pruned["val_roc_auc"], dt_pruned["val_pr_auc"], dt_pruned["val_f1"]),
        ("DecisionTree (ccp_alpha=0.10)", dt_ccp["val_roc_auc"], dt_ccp["val_pr_auc"], dt_ccp["val_f1"]),
        ("RandomForest (balanced)", rf_val["roc_auc"], rf_val["pr_auc"], rf_val["f1"]),
        ("XGBoost (early_stopping)", xgb_val["roc_auc"], xgb_val["pr_auc"], xgb_val["f1"]),
        ("LightGBM (baseline)", lgbm_val["roc_auc"], lgbm_val["pr_auc"], lgbm_val["f1"]),
        ("CatBoost (nativ NaN+cat)", cb_val["roc_auc"], cb_val["pr_auc"], cb_val["f1"]),
        ("LightGBM (Optuna tuned)", opt_val["roc_auc"], opt_val["pr_auc"], opt_val["f1"]),
    ]

    print("\n=== TABEL MARKDOWN (Validation — copiază în README.md) ===")
    print("| Model | Val ROC-AUC | Val PR-AUC | Val F1 |")
    print("| :--- | :---: | :---: | :---: |")
    for m_name, m_roc, m_pr, m_f1 in val_rows:
        print(f"| {m_name} | {m_roc:.4f} | {m_pr:.4f} | {m_f1:.4f} |")

    print("\n=== TABEL MARKDOWN (Test final — copiază în README.md) ===")
    print("| Model (Test Hold-Out) | Test ROC-AUC | Test PR-AUC | Test F1 |")
    print("| :--- | :---: | :---: | :---: |")
    for m_name, res in [
        ("RandomForest (balanced)", rf_test),
        ("LR Balanced (RandomizedSearchCV)", rs_test),
        ("LightGBM (Optuna 25 trials)", opt_test),
    ]:
        print(
            f"| {m_name} | {res['roc_auc']:.4f} | "
            f"{res['pr_auc']:.4f} | {res['f1']:.4f} |"
        )

    metrics_summary["val_models"] = {
        name: {"roc_auc": round(r, 4), "pr_auc": round(p, 4), "f1": round(f, 4)}
        for name, r, p, f in val_rows
    }
    metrics_summary["diagnostic_leakage_val"] = lr_leak
    metrics_summary["test_models"] = {
        "random_forest": rf_test,
        "lr_randomized_search": rs_test,
        "lgbm_optuna": opt_test,
    }
    metrics_summary["cv_oof"] = {"pr_auc": oof_pr, "roc_auc": oof_roc, "f1": oof_f1}
    metrics_summary["optuna_best_cv_pr_auc"] = float(study.best_value)
    metrics_summary["optuna_best_params"] = study.best_params
    metrics_summary["top4_permutation_importance_val"] = top4_perm
    metrics_summary["shap_additivity_verified"] = additivity_ok

    save_metrics_json("fraud", metrics_summary)


if __name__ == "__main__":
    main()