"""Probability metrics, ordinary case bootstrap, and training-only OOF threshold."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_curve, roc_auc_score, average_precision_score,
    brier_score_loss, log_loss, confusion_matrix, accuracy_score, f1_score,
    balanced_accuracy_score)
from .modeling import (FEATURE_COLS, SEED, CV_FOLDS, bootstrap_aucs,
                       calibration_stats, calibration_bins)


def choose_threshold(y,p):
    fpr,tpr,thresholds=roc_curve(y,p,drop_intermediate=False)
    keep=np.isfinite(thresholds)&(thresholds>=0)&(thresholds<=1)
    candidates=pd.DataFrame({"Threshold":thresholds[keep],"Sensitivity":tpr[keep],
        "Specificity":1-fpr[keep],"Youden_J":tpr[keep]-fpr[keep]})
    best=float(candidates.Youden_J.max())
    if best<=0: raise RuntimeError("No positive Youden index on training OOF predictions.")
    ties=np.isclose(candidates.Youden_J,best,rtol=0,atol=1e-12)
    threshold=float(candidates.loc[ties,"Threshold"].max())
    candidates["Selected"]=candidates.Threshold.eq(threshold)
    return threshold,candidates


def oof_predictions(pipe,train):
    y=train.target_pt.to_numpy(dtype=int)
    cv=StratifiedKFold(n_splits=CV_FOLDS,shuffle=True,random_state=SEED)
    oof=np.full(len(train),np.nan); fold_ids=np.zeros(len(train),dtype=int); rows=[]
    for i,(fit_idx,val_idx) in enumerate(cv.split(train[FEATURE_COLS], y),1):
        model=clone(pipe).fit(train.iloc[fit_idx][FEATURE_COLS],y[fit_idx])
        p=model.predict_proba(train.iloc[val_idx][FEATURE_COLS])[:,1]
        if not np.isfinite(p).all() or not np.isin(fold_ids[val_idx], [0]).all():
            raise RuntimeError("Invalid or repeated OOF prediction.")
        oof[val_idx]=p; fold_ids[val_idx]=i
        rows.append({"Fold":i,"Fit_N":len(fit_idx),"OOF_N":len(val_idx),
            "OOF_events":int(y[val_idx].sum()),"AUROC":roc_auc_score(y[val_idx],p)})
    if not np.isfinite(oof).all() or (fold_ids==0).any():
        raise RuntimeError("Incomplete OOF coverage.")
    return oof,fold_ids,pd.DataFrame(rows)


def classifier_metrics(y,p,threshold):
    pred=(p>=threshold).astype(int)
    tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
    return dict(Threshold=threshold,Accuracy=accuracy_score(y,pred),
                Balanced_accuracy=balanced_accuracy_score(y,pred),
                Sensitivity=tp/(tp+fn),Specificity=tn/(tn+fp),
                Precision=tp/(tp+fp) if tp+fp else np.nan,
                F1=f1_score(y,pred,zero_division=0),
                Macro_F1=f1_score(y,pred,average="macro",zero_division=0),
                TN=tn,FP=fp,FN=fn,TP=tp,Youden_J=tp/(tp+fn)+tn/(tn+fp)-1)


def probability_metrics(y,p):
    brier=brier_score_loss(y,p)
    cal=calibration_stats(y,p)
    return dict(N=len(y),Events=int(y.sum()),Prevalence=y.mean(),
                AUROC=roc_auc_score(y,p), AP=average_precision_score(y,p),
                Brier=brier,Brier_skill=1-brier/(y.mean()*(1-y.mean())),
                Log_loss=log_loss(y,p,labels=[0,1]),
                Cal_intercept=cal[0],Cal_intercept_CI_low=cal[1],Cal_intercept_CI_high=cal[2],
                Cal_slope=cal[3],Cal_slope_CI_low=cal[4],Cal_slope_CI_high=cal[5])


def evaluate_cohort(models,data,dataset,selected,threshold):
    y=data.target_pt.to_numpy(dtype=int)
    preds={n:m.predict_proba(data[FEATURE_COLS])[:,1] for n,m in models.items()}
    for n,p in preds.items():
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
            raise RuntimeError(f"Invalid predictions: {dataset}/{n}")
    # Original bootstrap jointly groups predictions of all seven fitted models.
    # Retain it to reproduce the archived confidence intervals; selection never uses the external cohort.
    ci,_=bootstrap_aucs(y,preds)
    rows=[]; bins=[]
    for n,p in preds.items():
        is_external=dataset.startswith("CVARD")
        role="primary" if n==selected else ("exploratory" if is_external else "comparison")
        row=dict(Dataset=dataset,Model=n,Role=role,**probability_metrics(y,p),
                 AUROC_CI_low=ci[n][0],AUROC_CI_high=ci[n][1])
        # Unlike the historical initial workbook, primary results use the prespecified training OOF cutoff.
        if n==selected: row.update(classifier_metrics(y,p,threshold))
        rows.append(row)
        bins.append(calibration_bins(y,p).assign(Dataset=dataset,Model=n,Role=role))
    pred_table=pd.DataFrame({"row_id":data.row_id,"target_pt":y,
                             **{n+"_probability":p for n,p in preds.items()}})
    return pd.DataFrame(rows),pd.concat(bins,ignore_index=True),preds,pred_table
