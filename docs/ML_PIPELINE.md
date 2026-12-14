# Machine Learning Pipeline

## Training & Selection Flow

```mermaid
flowchart TD
    Raw["Raw CSVs (data/raw or data/sample)"] --> Norm["Normalize Columns & Attack Labels"]
    Norm --> Clean["Convert Inf to NaN, Validate Drop Ratio"]
    Clean --> Dedup["Exact Feature+Label Deduplication"]
    Dedup --> Split["Time-Aware / Group-Aware / Stratified Split"]
    Split --> TrainSet["Train Split"]
    Split --> ValSet["Validation Split"]
    Split --> TestSet["Held-Out Test Split"]

    TrainSet --> FitLR["Logistic Regression (RobustScaler + Balanced)"]
    TrainSet --> FitRF["Random Forest (Balanced Class Weights)"]
    TrainSet --> FitXGB["XGBoost Classifier"]

    FitLR --> Select["Compare on Validation Set via Composite Score"]
    FitRF --> Select
    FitXGB --> Select

    Select --> Best["Selected Pipeline"]
    Best --> FinalEval["Single Unbiased Evaluation on Test Split"]
    FinalEval --> Persist["Save Joblib Bundle + Verify Reload Parity"]
    FinalEval --> Explain["Global SHAP Summary + Plots"]
```

## Leakage Prevention Measures

- **Identifier Exclusion**: `flow_id`, `source_ip`, `destination_ip`, `source_port`, `timestamp`, and label columns are stripped prior to feature extraction.
- **Deduplication Before Splitting**: Exact duplicate feature vectors (`drop_duplicates(subset=feature_columns)`) are removed before splitting so identical flows do not appear in both training and evaluation sets.
- **Train-Only Statistics**: `SimpleImputer(strategy="median")`, `RobustScaler()`, and `feature_schema` defaults/ranges are fit exclusively on `X_train`.
- **Single-Use Held-Out Test Set**: Candidate model selection happens strictly on `X_val`; `X_test` is evaluated once on the winning pipeline (including ROC-AUC and PR-AUC).

## Model Selection Criterion

Because intrusion detection datasets are heavily imbalanced toward benign traffic, selecting by raw accuracy can mask missed attacks. SENTINEL scores candidates on the validation split using:

$$\text{Selection Score} = 0.50 \times \text{Macro F1} + 0.30 \times \text{Recall} + 0.20 \times (1 - \text{FPR})$$

## Explainability (SHAP)

- **Tree Models (Random Forest, XGBoost)**: `shap.TreeExplainer`
- **Linear Model (Logistic Regression)**: `shap.LinearExplainer`
- **Fallback**: If SHAP computation fails, SENTINEL falls back to normalized intrinsic feature importances (`feature_importances_` or `abs(coef_)`) and marks `"is_shap": false` in API responses.
- **Caveat**: Feature attributions explain model reliance, not causal network security root causes.
