"""Leakage-safe fraud model evaluation: train/validation/test, frozen test, SHAP."""
import json, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"outputs"
DATA=ROOT/"data"/"creditcard.csv"
SEED=42
FEATURES=[f"V{i}" for i in range(1,29)]+["Amount","Hour"]

def load_data(path=DATA):
    d=pd.read_csv(path)
    required=set(FEATURES[:-1]+["Time","Class"])
    missing=sorted(required-set(d.columns))
    if missing: raise ValueError(f"Missing columns: {missing}")
    if d.isna().any().any(): raise ValueError("Missing values found.")
    if set(d.Class.unique())!={0,1}: raise ValueError("Class must contain both 0 and 1.")
    d=d.copy()
    d["Hour"]=((d["Time"]//3600)%24).astype(float)
    return d

def metrics(y,p,t=.5):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float); pred=(p>=t).astype(int)
    return {"threshold":float(t),"precision":float(precision_score(y,pred,zero_division=0)),
      "recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),
      "roc_auc":float(roc_auc_score(y,p)),"pr_auc":float(average_precision_score(y,p)),
      "tp":int(((y==1)&(pred==1)).sum()),"fp":int(((y==0)&(pred==1)).sum()),
      "tn":int(((y==0)&(pred==0)).sum()),"fn":int(((y==1)&(pred==0)).sum()),
      "n":int(len(y)),"fraud":int(y.sum())}

def preprocessor():
    return ColumnTransformer([("scale",StandardScaler(),FEATURES)],remainder="drop",verbose_feature_names_out=False)

def models():
    return {
      "Logistic Regression (class-weighted)":Pipeline([("prep",preprocessor()),("model",LogisticRegression(class_weight="balanced",max_iter=3000,random_state=SEED))]),
      "Logistic Regression + SMOTE":ImbPipeline([("prep",preprocessor()),("smote",SMOTE(random_state=SEED,k_neighbors=5)),("model",LogisticRegression(max_iter=3000,random_state=SEED))]),
      "Random Forest":Pipeline([("prep",preprocessor()),("model",RandomForestClassifier(n_estimators=350,max_depth=12,min_samples_leaf=2,class_weight="balanced_subsample",random_state=SEED,n_jobs=-1))]),
      "XGBoost":Pipeline([("prep",preprocessor()),("model",XGBClassifier(n_estimators=350,max_depth=5,learning_rate=.06,subsample=.85,colsample_bytree=.85,reg_lambda=2,eval_metric="aucpr",tree_method="hist",random_state=SEED,n_jobs=-1))])
    }

def select_threshold(y,p,min_precision=.85):
    pr,rc,ts=precision_recall_curve(y,p)
    valid=np.flatnonzero(pr[:-1]>=min_precision)
    if len(valid):
        i=valid[np.argmax(rc[:-1][valid])]
        rule=f"Maximize validation recall with precision >= {min_precision:.0%}"
    else:
        f=2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-12)
        i=int(np.argmax(f)); rule="Fallback: maximize validation F1; precision target unattainable"
    return float(ts[i]),rule

def autoencoder_eval(Xtr,ytr,Xv,yv,Xte,yte):
    # Scaler and autoencoder see only legitimate training rows.
    scaler=StandardScaler()
    legit=Xtr.loc[np.asarray(ytr)==0]
    a=scaler.fit_transform(legit); v=scaler.transform(Xv); te=scaler.transform(Xte)
    ae=MLPRegressor(hidden_layer_sizes=(24,10,24),max_iter=250,early_stopping=True,random_state=SEED)
    ae.fit(a,a)
    ve=np.mean((v-ae.predict(v))**2,axis=1)
    xe=np.mean((te-ae.predict(te))**2,axis=1)
    cutoff=float(np.quantile(ve[np.asarray(yv)==0],.99))
    vs=ve/max(cutoff,1e-12); xs=xe/max(cutoff,1e-12)
    return {"validation":metrics(yv,vs,1),"threshold":cutoff,"v_scores":vs}

def shap_outputs(name,estimator,Xtrain,Xtest):
    model=estimator.named_steps["model"]; prep=estimator.named_steps["prep"]
    Xt=prep.transform(Xtest); Xb=prep.transform(Xtrain); names=prep.get_feature_names_out()
    rng=np.random.default_rng(SEED)
    idx=rng.choice(len(Xtest),min(500,len(Xtest)),replace=False)
    bg_idx=rng.choice(len(Xtrain),min(200,len(Xtrain)),replace=False)
    sample=Xt[idx]; background=Xb[bg_idx]
    if hasattr(model,"feature_importances_"):
        explainer=shap.TreeExplainer(model)
        method="SHAP TreeExplainer"
    else:
        explainer=shap.LinearExplainer(model,background)
        method="SHAP LinearExplainer"
    vals=explainer.shap_values(sample)
    if isinstance(vals,list): vals=vals[-1]
    vals=np.asarray(vals)
    if vals.ndim==3: vals=vals[:,:,-1]
    mean=np.abs(vals).mean(axis=0); order=np.argsort(mean)[::-1][:12]
    info={"method":method,"model":name,"sample_size":len(idx),"background_size":len(bg_idx),
      "features":[{"feature":str(names[i]),"mean_abs_shap":float(mean[i])} for i in order],
      "caveat":"Global associations, not causation. V1-V28 are anonymized PCA components. SHAP values explain this fitted model, not the underlying real-world cause of fraud."}
    plt.figure()
    shap.summary_plot(vals,sample,feature_names=names,max_display=12,show=False)
    plt.tight_layout(); plt.savefig(OUT/"shap_summary.png",dpi=160,bbox_inches="tight"); plt.close()
    plt.figure()
    shap.summary_plot(vals,sample,feature_names=names,plot_type="bar",max_display=12,show=False)
    plt.tight_layout(); plt.savefig(OUT/"shap_global_importance.png",dpi=160,bbox_inches="tight"); plt.close()
    (OUT/"explainability.json").write_text(json.dumps(info,indent=2))
    return info

def run_pipeline(data=None):
    OUT.mkdir(exist_ok=True)
    d=load_data() if data is None else data.copy()
    if "Hour" not in d: d["Hour"]=((d["Time"]//3600)%24).astype(float)
    X=d[FEATURES].astype(float); y=d.Class.astype(int)
    Xtr,Xrem,ytr,yrem=train_test_split(X,y,test_size=.4,stratify=y,random_state=SEED)
    Xv,Xte,yv,yte=train_test_split(Xrem,yrem,test_size=.5,stratify=yrem,random_state=SEED)
    fitted={}; vp={}; vm={}
    for name,est in models().items():
        print("Training",name,flush=True); est.fit(Xtr,ytr); fitted[name]=est
        vp[name]=est.predict_proba(Xv)[:,1]
        vm[name]=metrics(yv,vp[name],.5)
    best=max(vm,key=lambda n:vm[n]["pr_auc"])
    # Evaluate only the validation-selected candidate on the untouched test set.
    tp_best=fitted[best].predict_proba(Xte)[:,1]
    threshold,rule=select_threshold(yv,vp[best],.85)
    val_final=metrics(yv,vp[best],threshold); test_final=metrics(yte,tp_best,threshold)
    ae=autoencoder_eval(Xtr,ytr,Xv,yv,Xte,yte)
    pd.DataFrame({"actual":np.asarray(yv),"probability":vp[best]}).to_csv(OUT/"validation_predictions.csv",index=False)
    pd.DataFrame({"actual":np.asarray(yte),"probability":tp_best}).to_csv(OUT/"test_predictions.csv",index=False)
    comp=[{"model":n,"validation":vm[n],"selected":n==best} for n in vm]
    comp.append({"model":"Autoencoder (unsupervised)","validation":ae["validation"],"selected":False})
    result={
      "protocol":{"split":"60% train / 20% validation / 20% untouched test","stratified":True,"seed":SEED,
        "preprocessing":"StandardScaler fitted within training-only pipelines","smote":"Training rows only",
        "model_selection":"Highest validation PR-AUC","threshold_selection":rule,"threshold_selected_on":"Validation only",
        "test_usage":"Only the validation-selected supervised model is evaluated on the untouched test set; candidate comparison and threshold selection use validation data only"},
      "dataset":{"rows":len(d),"fraud":int(y.sum()),"fraud_rate_pct":float(y.mean()*100),
        "train_rows":len(Xtr),"validation_rows":len(Xv),"test_rows":len(Xte),
        "train_fraud":int(ytr.sum()),"validation_fraud":int(yv.sum()),"test_fraud":int(yte.sum())},
      "selected_model":best,"selected_model_validation":vm[best],"threshold":threshold,
      "validation_at_threshold":val_final,"final_test":test_final,"model_comparison":comp,
      "autoencoder_threshold":ae["threshold"],
      "limitations":["The 50,000-row repository sample contains all 492 fraud cases and has 0.984% fraud prevalence, above the original population rate.","Precision and alert volume will differ at population prevalence.","V1-V28 are anonymized PCA components.","Offline test performance is not evidence of production performance or realized savings."]}
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    # Validation curves for model selection only.
    plt.figure(figsize=(8,6))
    for n,p in vp.items():
        pr,rc,_=precision_recall_curve(yv,p); plt.plot(rc,pr,label=f"{n} (AP={vm[n]['pr_auc']:.3f})")
    plt.axhline(.85,ls="--",lw=1,label="85% precision target")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Validation PR Curves"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(OUT/"pr_curves.png",dpi=160); plt.close()
    cm=confusion_matrix(yte,tp_best>=threshold)
    plt.figure(figsize=(5,4)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=["Legitimate","Fraud"],yticklabels=["Legitimate","Fraud"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Untouched Test Confusion Matrix ({best})"); plt.tight_layout()
    plt.savefig(OUT/"confusion_matrix.png",dpi=160); plt.close()
    counts=y.value_counts().sort_index()
    plt.figure(figsize=(5,4)); plt.bar(["Legitimate","Fraud"],[int(counts.get(0,0)),int(counts.get(1,0))])
    plt.title(f"Repository Sample Class Balance ({y.mean():.3%} fraud)"); plt.ylabel("Transactions"); plt.tight_layout()
    plt.savefig(OUT/"class_imbalance.png",dpi=160); plt.close()
    model=fitted[best].named_steps["model"]
    imp=model.feature_importances_ if hasattr(model,"feature_importances_") else np.abs(model.coef_[0])
    s=pd.Series(imp,index=FEATURES).sort_values().tail(12)
    plt.figure(figsize=(8,5)); s.plot(kind="barh"); plt.title(f"Model Feature Importance ({best})"); plt.tight_layout()
    plt.savefig(OUT/"feature_importance.png",dpi=160); plt.close()
    ae_scores=ae["v_scores"]; labels=np.asarray(yv)
    plt.figure(figsize=(8,5)); plt.hist(ae_scores[labels==0],bins=50,alpha=.6,density=True,label="Legitimate validation")
    plt.hist(ae_scores[labels==1],bins=50,alpha=.6,density=True,label="Fraud validation"); plt.axvline(1,ls="--",c="black",label="Validation cutoff")
    plt.title("Autoencoder Validation Anomaly Scores"); plt.legend(); plt.tight_layout()
    plt.savefig(OUT/"autoencoder_error.png",dpi=160); plt.close()
    result["explainability"]=shap_outputs(best,fitted[best],Xtr,Xte)
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({"selected_model":best,"validation_pr_auc":vm[best]["pr_auc"],"threshold":threshold,"validation":val_final,"final_test":test_final,"split":result["dataset"]},indent=2),flush=True)
    return result

if __name__=="__main__": run_pipeline()
