"""Build a concise results notebook from freshly generated evaluation artifacts."""
import json
from pathlib import Path
R=Path(__file__).resolve().parent
m=json.loads((R/"outputs/metrics.json").read_text())
def md(s): return {"cell_type":"markdown","metadata":{},"source":s.splitlines(True)}
def code(s): return {"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":s.splitlines(True)}
d=m["dataset"]; t=m["final_test"]; v=m["validation_at_threshold"]
rows="\n".join(f"| {x['model']} | {x['validation']['pr_auc']:.4f} | {x['test_at_0_5']['pr_auc']:.4f} |" for x in m["model_comparison"])
cells=[
md("""# Credit Card Fraud Detection: Leakage-Safe Evaluation

This notebook documents a stratified 60/20/20 train/validation/test protocol. Preprocessing and SMOTE are fitted on training rows only. Model choice and threshold selection use validation data only. The selected model is evaluated on the untouched test split once.

## Reproduce
Run the pipeline cell to retrain the models and regenerate the figures and metrics.
"""),
md(f"""## Dataset and split audit

- Rows: **{d['rows']:,}**, fraud cases: **{d['fraud']:,}**, sample fraud prevalence: **{d['fraud_rate_pct']:.3f}%**
- Train: {d['train_rows']:,} rows / {d['train_fraud']} fraud
- Validation: {d['validation_rows']:,} rows / {d['validation_fraud']} fraud
- Untouched test: {d['test_rows']:,} rows / {d['test_fraud']} fraud

The repository sample contains all 492 fraud cases and a sampled set of legitimate transactions. Its prevalence is higher than the original population.
"""),
md("## Model comparison\n\nModels are selected using validation PR-AUC. Test PR-AUC is shown as final diagnostic only.\n\n| Model | Validation PR-AUC | Test PR-AUC |\n|---|---:|---:|\n"+rows),
md(f"""## Frozen operating point

- Selected model: **{m['selected_model']}**
- Threshold: **{m['threshold']:.6f}**, selected on validation only
- Validation precision / recall: **{v['precision']:.3f} / {v['recall']:.3f}**

## Untouched test performance

- Precision: **{t['precision']:.3f}**
- Recall: **{t['recall']:.3f}**
- F1: **{t['f1']:.3f}**
- ROC-AUC: **{t['roc_auc']:.4f}**
- PR-AUC: **{t['pr_auc']:.4f}**
- TP / FP / TN / FN: **{t['tp']} / {t['fp']} / {t['tn']} / {t['fn']}**
"""),
md("""## Evaluation visuals

Validation precision-recall curves:

![Validation PR curves](outputs/pr_curves.png)

Untouched test confusion matrix:

![Test confusion matrix](outputs/confusion_matrix.png)

SHAP global summary:

![SHAP summary](outputs/shap_summary.png)

SHAP global importance:

![SHAP importance](outputs/shap_global_importance.png)
"""),
md("## Explainability\n\n"+ "\n".join(f"- {x['feature']}: mean absolute SHAP {x['mean_abs_shap']:.6f}" for x in m.get("explainability",{}).get("features",[]) if "mean_abs_shap" in x)+"\n\nSHAP describes model associations, not causal effects. V1-V28 are anonymized PCA components."),
code("""from pipeline import run_pipeline
# Uncomment to retrain and regenerate all outputs:
# metrics = run_pipeline()
"""),
md("## Limitations\n\n"+"\n".join("- "+x for x in m["limitations"])+"\n\nNo savings estimate is reported because verified chargeback, recovery and intervention outcomes are unavailable.")
]
nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}},"nbformat":4,"nbformat_minor":5}
(R/"Fraud_Detection_Analysis.ipynb").write_text(json.dumps(nb,indent=2,ensure_ascii=False)+"\n")
print("Notebook regenerated from latest metrics.")
