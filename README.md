# NovaCommerce ML Pipeline

Pipeline de machine learning pentru detectarea fraudei, estimarea valorii comenzilor, validarea unei serii temporale și segmentarea clienților.

## Structura proiectului

```text
novacommerce-ml-pipeline/
├── data/
├── llm_cli/
│   ├── .env.example
│   └── cli.py
├── models/
├── outputs/
│   └── figures/
├── src/
│   ├── 01_fraud_classification.py
│   ├── 02_regression_extrapolation.py
│   ├── 03_timeseries_validation.py
│   ├── 04_customer_segmentation.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## Instalare și rulare

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src\01_fraud_classification.py
python src\02_regression_extrapolation.py
python src\03_timeseries_validation.py
python src\04_customer_segmentation.py
```

## 1. Detectarea fraudei

Dataset-ul conține 2000 de rânduri, iar rata fraudei este 8.15%.

### Metrici de validare

| Model | ROC-AUC | PR-AUC | F1 |
| :--- | ---: | ---: | ---: |
| LogisticRegression (prag 0.50) | 0.8246 | 0.4162 | 0.3000 |
| LogisticRegression (prag 0.30) | 0.8246 | 0.4162 | 0.3200 |
| LogisticRegression (balanced) | 0.8052 | 0.3969 | 0.3248 |
| DecisionTree (max_depth=None) | 0.6474 | 0.1829 | 0.3607 |
| DecisionTree (max_depth=4) | 0.7421 | 0.4061 | 0.4000 |
| DecisionTree (ccp_alpha=0.10) | 0.5000 | 0.0800 | 0.0000 |
| RandomForest (balanced) | 0.8516 | 0.5177 | 0.4500 |
| XGBoost (early_stopping) | 0.8476 | 0.4315 | 0.2162 |
| LightGBM (baseline) | 0.8463 | 0.4613 | 0.3415 |
| CatBoost (nativ NaN+cat) | 0.8466 | 0.4051 | 0.2105 |
| LightGBM (Optuna tuned) | 0.8514 | 0.4167 | 0.4691 |

### Metrici pe test

| Model | Prag | Accuracy | ROC-AUC | PR-AUC | Precision | Recall | F1 | F1-Macro | F1-Weighted |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random_forest | 0.5000 | 0.8775 | 0.8752 | 0.5748 | 0.3667 | 0.6667 | 0.4731 | 0.7019 | 0.8929 |
| lr_randomized_search | 0.5000 | 0.8300 | 0.8894 | 0.5797 | 0.2941 | 0.7576 | 0.4237 | 0.6620 | 0.8610 |
| lgbm_optuna | 0.5000 | 0.8675 | 0.8695 | 0.5537 | 0.3276 | 0.5758 | 0.4176 | 0.6714 | 0.8834 |

### Diagnostic target leakage

Evaluare pe validare: prag 0.5000, accuracy 0.9800, ROC-AUC 0.9927, PR-AUC 0.9519, precision 0.9615, recall 0.7812, F1 0.8621, F1-Macro 0.9256, F1-Weighted 0.9790.

### Validare încrucișată și Optuna

- CV OOF: PR-AUC 0.4266, ROC-AUC 0.8803, F1 0.4627.
- Cea mai bună PR-AUC CV pentru Optuna: 0.5404.
- Parametri Optuna: `n_estimators=138`, `learning_rate=0.0251`, `num_leaves=18`, `max_depth=9`, `min_child_samples=49`.
- SHAP additivity verificată: `true`.

Top 4 variabile din permutation importance pe validare:

| Feature | Mean drop | Std |
| :--- | ---: | ---: |
| nr_incercari_card | 0.3875 | 0.0235 |
| ore_de_la_creare_cont | 0.1971 | 0.0353 |
| rata_retur_istoric | 0.1266 | 0.0404 |
| cod_postal_zona | 0.0653 | 0.0263 |

## 2. Regresie pentru valoarea comenzilor

Corelația Pearson dintre `suprafata_colet_dm2` și `greutate_kg` este 0.9999. În target există 2 valori zero în train și 0 în test.

### Modele pe segmentul 2025

| Model | MAE | RMSE | RMSE/MAE | R2 | MAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| LinearRegression | 95.95 | 200.10 | 2.085 | 0.9253 | 6.08 |
| Ridge(1.0) | 95.78 | 200.32 | 2.091 | 0.9251 | 6.08 |
| Lasso(5.0) | 94.05 | 199.39 | 2.120 | 0.9258 | 5.96 |
| Lasso(500.0) | 442.14 | 530.33 | 1.199 | 0.4750 | 33.76 |
| ElasticNet(0.5) | 103.62 | 206.58 | 1.993 | 0.9203 | 7.14 |

Coeficienții standardizați sunt disponibili în `outputs/metrics_regression.json`.

### Extrapolare pe 2026_viitor

Valorile reale: maxim 4761.50; medie 3912.64.

| Model | Pred Max | Pred Mean | R2 | MAE |
| :--- | ---: | ---: | ---: | ---: |
| RandomForestRegressor | 3218.31 | 3016.78 | -5.5514 | 895.86 |
| Ridge(alpha=1.0) | 4718.13 | 3943.88 | 0.9347 | 76.99 |

RandomForestRegressor se plafonează deoarece arborii nu extrapolează dincolo de valorile maxime observate în 2025, în timp ce Ridge păstrează trendul liniar.

## 3. Validarea seriei temporale

După eliminarea lagurilor și a valorilor lipsă rămân 248 de rânduri.

### Rezumat cross-validation

| Strategie CV | MAE mediu | Std dev | Gap |
| :--- | ---: | ---: | :--- |
| TimeSeriesSplit expanding | 296.5481 | 130.4146 | 5 rânduri / 6 zile |
| TimeSeriesSplit sliding, max_train=60 | 396.3857 | 266.8661 | 5 rânduri / 6 zile |
| KFold shuffled | 257.2574 | 28.8306 | temporal leakage |

Detaliile fiecărui fold sunt disponibile în `outputs/metrics_timeseries.json`.

## 4. Segmentarea clienților

Dataset-ul brut conține 301 de rânduri; după eliminarea unui outlier (`venit_lunar_ron > 50000`) rămân 300 de rânduri.

### K-Means pe date brute

- K=3, inertia: 638794659.57.
- Distribuția clusterelor: 0: 200, 1: 1, 2: 100.

### K-Means pe date curate și scalate

| K | Inertia | Silhouette | n_iter |
| ---: | ---: | ---: | ---: |
| 1 | 2400.00 | N/A | 2 |
| 2 | 611.92 | 0.6577 | 3 |
| 3 | 152.11 | 0.7164 | 2 |
| 4 | 134.77 | 0.5748 | 6 |
| 5 | 118.88 | 0.4298 | 7 |
| 6 | 111.16 | 0.2273 | 12 |

Distribuția pentru K=3: cluster 0: 100, cluster 1: 100, cluster 2: 100.

### PCA

- PCA brut, 2 componente: EVR `[0.9954, 0.0042]`.
- StandardScaler + PCA, 2 componente: EVR `[0.9282, 0.0277]`.
- PCA care reține 95% din varianță: 2 componente, EVR `[0.9282, 0.0277]`.
- MSE de reconstrucție pe test, după scalare: 0.0483.

## Anti-Leakage & Diagnostic

În pipeline-ul de fraudă, `status_final_procesare` este eliminată din `X` înainte de split prin `FRAUD_DROP_COLS` și este folosită exclusiv într-un test diagnostic izolat pentru a demonstra inflația artificială a scorurilor. Coloana `coloana_goala` (100% NaN) este, de asemenea, eliminată explicit. Datele sunt împărțite stratificat 60/20/20, iar `ColumnTransformer` este potrivit strict pe train, fără refit pe val/test. Transformarea este aplicată strict pe val/test, iar pentru StandardScaler + PCA, scalerul și PCA sunt potrivite exclusiv pe train și aplicate cu `transform()` pe test. În seria temporală, lagul este creat cu `shift(1)`, iar TimeSeriesSplit folosește `gap=5` pentru a preveni leakage-ul temporal.

## Vizualizări

### SHAP beeswarm

![SHAP beeswarm](outputs/figures/shap_beeswarm.png)

### SHAP waterfall

![SHAP waterfall](outputs/figures/shap_waterfall.png)

### SHAP bar

![SHAP bar](outputs/figures/shap_bar.png)

### K-Means elbow

![K-Means elbow și Silhouette](outputs/figures/kmeans_elbow.png)

## Artefacte

- Metrici: `outputs/metrics_fraud.json`
- Metrici: `outputs/metrics_regression.json`
- Metrici: `outputs/metrics_timeseries.json`
- Metrici: `outputs/metrics_segmentation.json`
- Grafice: `outputs/figures/`
- Model: `models/novacommerce_best.joblib`
- Model: `models/lgbm_optuna_best.joblib`