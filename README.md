# Credit Card Fraud Detection | Leakage-Safe Model Evaluation

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-F7931E?logo=scikitlearn)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-classification-006ACC)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-evaluation%20dashboard-FF4B4B?logo=streamlit)](https://fraud-detection-ywooiuryujcxw7q2ss5hsy.streamlit.app/)

An end-to-end imbalanced classification case study using a reproducible train/validation/test protocol. The project compares class-weighted Logistic Regression, Logistic Regression with SMOTE, Random Forest and XGBoost, then explains the selected model with SHAP, using TreeExplainer for tree models or LinearExplainer for linear models.

## Live dashboard

**[Open the evaluation dashboard](https://fraud-detection-ywooiuryujcxw7q2ss5hsy.streamlit.app/)**

The threshold control changes validation diagnostics only. Final test metrics remain fixed at the threshold selected on validation data.

## Evaluation protocol

| Stage | Purpose | Rules |
|---|---|---|
| Train (60%) | Fit candidate models | Fit preprocessing here; SMOTE only inside the training pipeline |
| Validation (20%) | Select model and operating threshold | Select by PR-AUC; choose threshold to maximize recall subject to a precision target |
| Test (20%) | Final evaluation | Evaluate the selected model once at the frozen validation threshold |

All splits are stratified and reproducible with random_state=42. StandardScaler is part of each training pipeline, so it is never fitted on validation or test observations. SMOTE is also contained inside the training pipeline and cannot resample validation or test data.

**Primary metric:** average precision (area under the precision-recall curve). Accuracy is not a useful headline metric for this rare-event problem.

## Dataset

Public anonymized European credit-card transactions from September 2013. The repository includes 50,000 rows containing all 492 fraud cases plus a sample of legitimate transactions. The resulting 0.984% fraud share is higher than the original dataset's approximately 0.17% prevalence. Precision and alert volume therefore should not be extrapolated directly to the original population.

Features V1-V28 are anonymized PCA components. Amount and Time are available; Hour is derived from Time.

## Results and reproducibility

The generated results are stored in:

- [Evaluation metrics JSON](outputs/metrics.json)
- [Validation PR curves](outputs/pr_curves.png)
- [Untouched test confusion matrix](outputs/confusion_matrix.png)
- [SHAP summary plot](outputs/shap_summary.png)
- [SHAP global importance](outputs/shap_global_importance.png)
- [Explainability summary](outputs/explainability.json)
- [Regenerated analysis notebook](Fraud_Detection_Analysis.ipynb)

The metrics file records split counts, validation-only candidate comparison, the validation-selected threshold, and final untouched-test results for the selected supervised model only. Candidate test scores are deliberately not calculated or displayed. Results are regenerated automatically when the pipeline, data, dependencies or notebook generator changes.

## Run locally

```bash
git clone https://github.com/nur-alam-analytics/fraud-detection.git
cd fraud-detection
python -m venv .venv
pip install -r requirements.txt
python pipeline.py
python generate_notebook.py
streamlit run app.py
```

## Explainability

SHAP is run on a reproducible sample from the held-out test set after model selection. The explainer is selected to match the fitted model: TreeExplainer for tree models and LinearExplainer for linear models. The summary plot shows the direction and magnitude of each feature's contribution to model output; the global importance plot ranks mean absolute SHAP values.

These are model associations, not causal effects. Because V1-V28 are anonymized PCA components, their effects cannot be translated to original transaction characteristics. If a non-tree model is selected, the pipeline reports coefficient magnitudes rather than claiming to have generated tree SHAP values.

## Limitations

- The repository sample has a different fraud prevalence from the original population.
- The anonymized PCA features limit business interpretation.
- The train/validation/test split is random and stratified, not chronological. Because transaction time can matter in fraud detection, this evaluation does not establish performance on later transactions or under temporal drift; a chronological holdout and prospective monitoring are needed before operational use.
- Offline evaluation does not establish production performance, latency, stability, or operational suitability.
- No avoided-loss or savings estimate is reported because verified chargeback, recovery and intervention outcomes are not available.
- The selected threshold is a validation-based diagnostic, not a production decision. Real deployment requires cost information, human review, drift monitoring and prospective evaluation.

## Stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, SHAP, Matplotlib, Seaborn, Plotly and Streamlit.

MIT License.
