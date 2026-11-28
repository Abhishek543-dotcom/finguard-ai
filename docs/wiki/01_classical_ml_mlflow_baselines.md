# Chapter 01: Classical Machine Learning, Lakehouse SQL Features & MLflow Registry

> **Companion Notebook:** `notebooks/01_classical_ml_mlflow_baselines.ipynb`  
> **Primary Stack:** DuckDB, scikit-learn, LightGBM, Isolation Forest, MLflow Model Registry

## 1. Executive Overview & Conceptual Soundness
In enterprise financial services governed by **SR 11-7 (Federal Reserve Guidance on Model Risk Management)**, using an LLM to score raw numeric credit card transactions is an architectural anti-pattern: LLMs are non-deterministic, slow (hundreds of milliseconds), expensive, and weak at calibrated probability estimation on tabular ratios. **Classical Gradient-Boosted Decision Trees (LightGBM / XGBoost)** paired with deterministic SQL feature pipelines deliver millisecond p99 latency, calibrated risk probabilities, and auditable feature importances.

## 2. Mathematical Foundations

### 2.1 Why PR-AUC Beats Accuracy & ROC-AUC on Imbalanced Fraud Data
In fraud detection where positives represent only $2.5\%$ of transactions:
- **Accuracy Paradox:** Predicting `0` (legitimate) for every transaction achieves $97.5\%$ accuracy while missing $100\%$ of fraud.
- **ROC-AUC Blindspot:** False Positive Rate $\text{FPR} = \frac{FP}{FP + TN}$ stays deceptively tiny because $TN$ is massive ($97.5\%$ of the data).
- **Precision-Recall AUC (Average Precision):** Directly measures the trade-off between **Precision** (analyst alert fatigue) and **Recall** (fraud dollars caught):
$$\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}, \qquad \text{AP} = \sum_n (R_n - R_{n-1}) P_n$$

### 2.2 Gradient Boosting Objective (LightGBM)
LightGBM iteratively fits regression trees $f_t(x)$ to the negative gradient of the binary log-loss using leaf-wise tree growth with histogram binning:
$$\mathcal{L}^{(t)} = \sum_{i=1}^{n} \ell(y_i, \hat{y}_i^{(t-1)} + f_t(x_i)) + \Omega(f_t), \qquad \Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2$$

### 2.3 Isolation Forest (Unsupervised Zero-Day Anomaly Detection)
Randomly partitions feature space via axis-aligned splits. Anomalous transactions are isolated in fewer splits (shorter average path length $E[h(x)]$), producing anomaly score $s(x, n) = 2^{-E[h(x)] / c(n)} \in [0, 1]$.

## 3. Architecture & MLflow Alias Lifecycle
```text
data/transactions.csv ──► DuckDB SQL Feature View ──► Stratified 80/20 Split
                                                            │
          ┌─────────────────────────┬───────────────────────┴──────────────────────┐
          ▼                         ▼                                              ▼
   LogisticRegression         RandomForest                                    LightGBM
   (Linear Baseline)       (Bagged Challenger)                           (GBDT Challenger)
          └─────────────────────────┴───────────────────────┬──────────────────────┘
                                                            ▼
                            MLflow Tracking & Registry: models:/finguard_fraud_detector@champion
```

## 4. Key Hyperparameters & Design Trade-Offs
| Parameter | Role | Production Guidance |
| :--- | :--- | :--- |
| `class_weight="balanced"` | Re-weights minority fraud loss inversely to frequency | Essential when fraud rate < 5%; always recalibrate output probabilities (Platt / Isotonic) if raw probabilities drive dollar thresholds |
| `num_leaves` (LightGBM) | Controls tree complexity (default 31) | Keep $\le 2^{\text{max\_depth}} - 1$ to prevent overfitting on noisy fraud signals |
| Decision Threshold $\tau$ | Converts probability $p \in [0,1]$ to alert | Never hardcode 0.50; tune on validation PR curve against fraud dollar cost vs. analyst review cost |
| MLflow `@champion` Alias | Mutable pointer to validated model version | Allows instant rollback (`set_registered_model_alias`) without redeploying FastAPI containers |

## 5. Production Failure Modes & Anti-Patterns
1. **Target / Temporal Leakage:** Computing aggregations (`avg_spend_30d`) across future rows instead of point-in-time joins inflates offline PR-AUC while failing in production.
2. **Training-Serving Skew:** Computing features in pandas during training and SQL/Java in production causes subtle drift. Keeping feature definitions in DuckDB/Spark SQL prevents skew.
3. **Unmonitored Concept Drift:** Fraudsters adapt within weeks; track Population Stability Index (PSI) on input features and rolling Precision@k weekly.

## 6. Staff / Principal Interview Q&A
- **Q: Why did you train Logistic Regression AND Isolation Forest before LightGBM?**  
  *A:* SR 11-7 requires an interpretable baseline (`LogisticRegression`) to quantify marginal lift from nonlinear complexity, while `IsolationForest` provides an unsupervised signal resilient to novel, unlabeled fraud tactics.
- **Q: How do you safely replace a fraud model in production with zero downtime?**  
  *A:* Register the candidate in MLflow, assign `@challenger`, run shadow traffic comparing latency and score distributions against `@champion`, and flip the `@champion` alias once regression gates pass.
