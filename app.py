"""Dashboard: validation threshold explorer with frozen untouched-test results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import precision_score, recall_score, f1_score

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
st.set_page_config(page_title="Fraud Detection Evaluation",page_icon="🕵️",layout="wide")
st.sidebar.caption("[Source code & methodology](https://github.com/nur-alam-analytics/fraud-detection)")

@st.cache_data
def load():
    m=json.loads((OUT/"metrics.json").read_text())
    v=pd.read_csv(OUT/"validation_predictions.csv")
    return m,v

try: m,val=load()
except Exception as e:
    st.error(f"Evaluation artifacts unavailable: {e}. Run python pipeline.py first.")
    st.stop()

st.title("Credit Card Fraud Detection")
st.caption("Leakage-safe model selection, validation threshold tuning and untouched test evaluation.")
p=m["protocol"]; d=m["dataset"]; t=m["final_test"]
st.info("Stratified 60/20/20 split. Preprocessing and SMOTE are fitted on training rows only. Model selection and threshold tuning use validation data only. Final test metrics are frozen and are not affected by the slider.")
a,b,c,dcol=st.columns(4)
a.metric("Selected model",m["selected_model"])
b.metric("Validation PR-AUC",f"{m['selected_model_validation']['pr_auc']:.3f}")
c.metric("Final test PR-AUC",f"{t['pr_auc']:.3f}")
dcol.metric("Final test recall",f"{t['recall']:.1%}")
st.subheader("Dataset split")
x1,x2,x3,x4=st.columns(4)
x1.metric("Rows",f"{d['rows']:,}"); x2.metric("Fraud",f"{d['fraud']:,}")
x3.metric("Sample fraud rate",f"{d['fraud_rate_pct']:.3f}%"); x4.metric("Test rows",f"{d['test_rows']:,}")
st.subheader("Validation threshold explorer")
st.write("Adjust the threshold to explore validation precision and recall. This never changes the final test result.")
threshold=st.slider("Validation decision threshold",0.0,1.0,float(m["threshold"]),0.001)
truth=val.actual.to_numpy(); pred=(val.probability.to_numpy()>=threshold).astype(int)
q1,q2,q3=st.columns(3)
q1.metric("Validation precision",f"{precision_score(truth,pred,zero_division=0):.1%}")
q2.metric("Validation recall",f"{recall_score(truth,pred,zero_division=0):.1%}")
q3.metric("Validation F1",f"{f1_score(truth,pred,zero_division=0):.3f}")
st.subheader("Final untouched test result")
q1,q2,q3,q4=st.columns(4)
q1.metric("Precision",f"{t['precision']:.1%}"); q2.metric("Recall",f"{t['recall']:.1%}")
q3.metric("F1",f"{t['f1']:.3f}"); q4.metric("PR-AUC",f"{t['pr_auc']:.3f}")
cm=np.array([[t["tn"],t["fp"]],[t["fn"],t["tp"]]])
fig=px.imshow(cm,text_auto=True,color_continuous_scale="Blues",x=["Predicted legitimate","Predicted fraud"],y=["Actual legitimate","Actual fraud"],title=f"Untouched test confusion matrix at frozen threshold {m['threshold']:.4f}")
st.plotly_chart(fig,use_container_width=True)
st.subheader("Model comparison")
rows=[]
for z in m["model_comparison"]:
    rows.append({"Model":z["model"],"Validation PR-AUC":z["validation"]["pr_auc"],"Test PR-AUC":z["test_at_0_5"]["pr_auc"],"Selected on validation":z["selected"]})
st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
st.subheader("Explainability")
e=m.get("explainability",{})
if (OUT/"shap_summary.png").exists(): st.image(str(OUT/"shap_summary.png"),caption="SHAP summary: held-out test sample")
if (OUT/"shap_global_importance.png").exists(): st.image(str(OUT/"shap_global_importance.png"),caption="Mean absolute SHAP importance")
if e.get("features"): st.dataframe(pd.DataFrame(e["features"]),use_container_width=True,hide_index=True)
st.caption(e.get("caveat","SHAP not yet generated."))
st.subheader("Methodology and limitations")
st.markdown("- Model selection: validation PR-AUC only.\n- Threshold selection: validation data only.\n- StandardScaler fitted on training data; SMOTE applied only inside training pipeline.\n- Final test result is reported at the frozen validation-selected threshold.\n- Sample prevalence is higher than original population prevalence, affecting precision and alert volume.\n- V1-V28 are anonymized PCA components; SHAP is not causal.\n- No avoided-loss estimate is reported without verified intervention outcomes.")
st.download_button("Download evaluation metrics",json.dumps(m,indent=2),file_name="fraud_evaluation_metrics.json",mime="application/json")
