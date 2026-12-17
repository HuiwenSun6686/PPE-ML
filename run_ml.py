"""Reproduce the report-level PPE analysis with no plotting or fitted model downloads."""
import argparse
import json
import platform
from pathlib import Path
import importlib.metadata as md
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from src.modeling import (FEATURE_COLS, SEED, TEST_SIZE, CV_FOLDS, THREADS,
    make_models, fit_one_model, validate_levels)
from src.evaluation import (oof_predictions,choose_threshold,evaluate_cohort,
                            classifier_metrics,probability_metrics)
from src.interpretation import grouped_shap

ROOT=Path(__file__).resolve().parent

def read_data(path):
    data=pd.read_csv(path,dtype={c:str for c in FEATURE_COLS})
    if list(data.columns)!=["target_pt"]+FEATURE_COLS:
        raise ValueError(f"Unexpected columns: {path}")
    if data.isna().any().any() or data[FEATURE_COLS].eq("Missing").any().any():
        raise ValueError(f"Missing data: {path}; inputs must be complete cases.")
    if set(data.target_pt.unique())!={0,1}: raise ValueError(f"Expected binary labels: {path}")
    data.target_pt=data.target_pt.astype(int)
    # New anonymous row IDs are not predictors; preserve archive row order.
    data.insert(0,"row_id",np.arange(len(data),dtype=int)+1)
    return data

def save(df,path): df.to_csv(path,index=False)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--faers",type=Path,default=ROOT/"data/faers_processed.csv")
    ap.add_argument("--cvard",type=Path,default=ROOT/"data/cvard_processed.csv")
    ap.add_argument("--output",type=Path,default=ROOT/"outputs")
    ap.add_argument("--check-inputs",action="store_true",help="Validate input data and reproduce split counts without model fitting.")
    args=ap.parse_args()
    main_data=read_data(args.faers);ext=read_data(args.cvard)
    train,test=train_test_split(main_data,test_size=TEST_SIZE,random_state=SEED,stratify=main_data.target_pt)
    train=train.reset_index(drop=True);test=test.reset_index(drop=True)
    validate_levels(train,test,"FAERS internal test")
    validate_levels(train,ext,"CVARD external validation")
    cohorts={"FAERS internal test":test,"CVARD external validation":ext}
    counts=pd.DataFrame([{"Dataset":n,"N":len(d),"Events":int(d.target_pt.sum())} for n,d in
        {"FAERS development":main_data,"FAERS training":train,**cohorts}.items()])
    print(counts.to_string(index=False),flush=True)
    if args.check_inputs: return
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()): raise ValueError("Output directory must be empty (or choose a new --output).")
    save(counts,out/"cohort_counts.csv")
    specs=make_models()
    cv=StratifiedKFold(n_splits=CV_FOLDS,shuffle=True,random_state=SEED)
    models={};rows=[];tuning=[]
    for n,(model,grid,scaled) in specs.items():
        fitted,row,items=fit_one_model(train,n,model,grid,scaled,cv)
        models[n]=fitted;rows.append(row);tuning.extend(items)
        save(pd.DataFrame(rows),out/"cross_validation.csv")
        save(pd.DataFrame(tuning),out/"hyperparameter_search.csv")
    cvtable=pd.DataFrame(rows)
    selected=cvtable.loc[cvtable.CV_AUROC_mean.idxmax(),"Model"]
    print(f"Selected model by training CV AUROC: {selected}",flush=True)
    if selected!="LightGBM":
        raise RuntimeError("The selected model differs from the archived analysis (LightGBM). Check inputs and software versions.")
    pipe=models[selected]
    oof,fold_ids,fold_metrics=oof_predictions(pipe,train)
    y=train.target_pt.to_numpy(dtype=int)
    threshold,candidates=choose_threshold(y,oof)
    print(f"Training OOF Youden threshold: {threshold:.12g}",flush=True)
    save(fold_metrics,out/"oof_fold_metrics.csv")
    save(candidates,out/"oof_threshold_candidates.csv")
    save(pd.DataFrame({"row_id":train.row_id,"target_pt":y,"fold":fold_ids,"LightGBM_probability":oof}),out/"training_oof_predictions.csv")
    pd.DataFrame([dict(Dataset="FAERS training OOF",Model=selected,**probability_metrics(y,oof),
              **classifier_metrics(y,oof,threshold))]).to_csv(out/"training_oof_metrics.csv",index=False)
    tables=[];bin_tables=[];selected_probs={}
    for n,d in cohorts.items():
        tab,bins,preds,pred_table=evaluate_cohort(models,d,n,selected,threshold)
        tables.append(tab);bin_tables.append(bins);selected_probs[n]=preds[selected]
        name="faers_test" if n.startswith("FAERS") else "cvard"
        # External evaluation in the original executable included all models; label the non-selected ones exploratory.
        save(pred_table,out/(name+"_predictions.csv"))
    allmetrics=pd.concat(tables,ignore_index=True)
    save(allmetrics,out/"all_model_metrics.csv")
    primary=allmetrics[(allmetrics.Dataset=="FAERS internal test")|(allmetrics.Model==selected)]
    save(primary,out/"manuscript_metrics.csv")
    save(pd.concat(bin_tables,ignore_index=True),out/"calibration_bins.csv")
    cats=pipe.named_steps["encode"].categories_
    save(pd.DataFrame([(c,str(v),i,i==0) for c,levels in zip(FEATURE_COLS,cats) for i,v in enumerate(levels)],
                       columns=["Feature","Level","Code","Reference"]),out/"category_encoding.csv")
    model_text=pipe.named_steps["model"].booster_.model_to_string()
    shaps,rank,checks=grouped_shap(model_text,cats,cohorts,selected_probs)
    save(rank,out/"lightgbm_shap_importance.csv")
    save(checks,out/"lightgbm_shap_checks.csv")
    for n,d in shaps.items(): save(d,out/("faers_test_shap.csv" if n.startswith("FAERS") else "cvard_shap.csv"))
    manifest={"selected_model":selected,"seed":SEED,"test_size":TEST_SIZE,"cv_folds":CV_FOLDS,
              "threads":THREADS,"threshold":threshold,"python":platform.python_version(),
              "packages":{p:md.version(p) for p in ["numpy","pandas","scipy","scikit-learn","xgboost","lightgbm","openpyxl"]},
              "scope":"report-level PPE classification; not clinical risk prediction"}
    (out/"run_metadata.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("Done:",out,flush=True)

if __name__=="__main__":
    main()
