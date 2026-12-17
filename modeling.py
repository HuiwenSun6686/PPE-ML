"""Seven-model specification and statistical functions from the original PPE analysis."""
import json
import time
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV, ParameterGrid
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
SEED=2026
TEST_SIZE=0.30
CV_FOLDS=5
BOOTSTRAPS=500
THREADS=4
FEATURE_COLS = ["sex", "age_group", "wt_group", "dur_group", "drug_group"]
DUR_GROUP_ORDER = ["0-30 d", "31-60 d", "61-90 d", "91-120 d", "121-150 d",
                   "151-180 d", "181-360 d", "360 d+"]
def make_models():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    # Scaling is fitted inside each CV split, not on all training data beforehand.
    return {
      "ElasticNet": (LogisticRegression(penalty="elasticnet", solver="saga", max_iter=10000, random_state=SEED),
          {"C":[.01,.1,1,10],"l1_ratio":[.2,.5,.8]}, True),
      "LR": (LogisticRegression(solver="lbfgs", max_iter=2000, random_state=SEED),
          {"C":[.01,.1,1,10]}, True),
      "RF": (RandomForestClassifier(n_estimators=250,n_jobs=THREADS,random_state=SEED),
          {"max_depth":[6,12,None],"min_samples_leaf":[5,20]}, False),
      "LightGBM": (LGBMClassifier(objective="binary",n_jobs=THREADS,random_state=SEED,verbosity=-1),
          {"num_leaves":[15,31],"learning_rate":[.03,.05],"n_estimators":[200,400]}, False),
      "SVM": (CalibratedClassifierCV(estimator=LinearSVC(dual=False,max_iter=10000,random_state=SEED),
                                     method="sigmoid", cv=3, n_jobs=1),
          {"estimator__C":[.01,.1,1,10]}, True),
      "ANN": (MLPClassifier(activation="relu",solver="adam",max_iter=300,batch_size=256,
                            early_stopping=False,tol=1e-5,n_iter_no_change=15,random_state=SEED),
          {"hidden_layer_sizes":[(32,),(64,32)],"alpha":[.0001,.01]}, True),
      "XGBoost": (XGBClassifier(objective="binary:logistic",eval_metric="auc",subsample=.8,
              colsample_bytree=.8,min_child_weight=1,reg_lambda=1,tree_method="hist",
              n_jobs=THREADS,random_state=SEED),
          {"max_depth":[3,4],"learning_rate":[.03,.05],"n_estimators":[200,400]}, False)
    }

def encoder(train):
    preferred={"sex":["F","M"],"age_group":["0-60","61+"],"wt_group":["0-75","76+"],
               "dur_group":DUR_GROUP_ORDER,"drug_group":[]}
    categories=[]
    for c in FEATURE_COLS:
        actual=set(train[c])
        first=[v for v in preferred[c] if v in actual]
        categories.append(first+sorted(actual-set(first)))
    # Explicit category schema derived from training only; preserves original reference order.
    return OneHotEncoder(categories=categories,drop="first",handle_unknown="ignore",
                         sparse_output=False,dtype=np.float64)

def validate_levels(train, other, name):
    unknown = {c:sorted(set(other[c])-set(train[c])) for c in FEATURE_COLS}
    unknown = {c:v for c,v in unknown.items() if v}
    if unknown:
        raise ValueError(f"{name} has levels absent from the FAERS training set; verify category harmonization: {unknown}")

def fit_one_model(train,name,model,grid,scaled,cv):
    y=train.target_pt.to_numpy()
    print(f"\nTraining {name} ({len(ParameterGrid(grid))} parameter sets × {CV_FOLDS} folds)...",flush=True)
    start=time.monotonic()
    pipe=Pipeline([("encode",encoder(train)),("scale",StandardScaler() if scaled else "passthrough"),("model",model)])
    search=GridSearchCV(pipe,{"model__"+k:v for k,v in grid.items()},
                        scoring="roc_auc",cv=cv,n_jobs=1,refit=True,error_score="raise",verbose=0)
    search.fit(train[FEATURE_COLS],y)
    row={"Model":name,"CV_AUROC_mean":search.best_score_,
         "CV_AUROC_SD":search.cv_results_["std_test_score"][search.best_index_],
         "Best_parameters":json.dumps(search.best_params_),
         "Seconds":round(time.monotonic()-start,1)}
    tuning=[]
    for i,p in enumerate(search.cv_results_["params"]):
        item={"Model":name,"Parameters":json.dumps(p),"Mean_AUROC":search.cv_results_["mean_test_score"][i],
              "SD_AUROC":search.cv_results_["std_test_score"][i],"Rank":search.cv_results_["rank_test_score"][i]}
        item.update({f"Fold_{j+1}":search.cv_results_[f"split{j}_test_score"][i] for j in range(CV_FOLDS)})
        tuning.append(item)
    print(f"  {name}: CV AUROC={search.best_score_:.5f}; {search.best_params_}",flush=True)
    return search.best_estimator_,row,tuning

def bootstrap_aucs(y, preds):
    # Exact ordinary case bootstrap on grouped (outcome, prediction-vector) rows.
    # Many reports share categorical profiles; grouping avoids repeated sorting of huge arrays.
    names=list(preds)
    mat=np.column_stack([y]+[preds[n] for n in names])
    unique,counts=np.unique(mat,axis=0,return_counts=True)
    rng=np.random.default_rng(SEED)
    vals=[]
    for _ in range(BOOTSTRAPS):
        w=rng.multinomial(len(y),counts/counts.sum())
        ix=w>0
        yy=unique[ix,0]
        if len(np.unique(yy))<2:
            continue
        vals.append([roc_auc_score(yy,unique[ix,j+1],sample_weight=w[ix]) for j in range(len(names))])
    if not vals:
        raise ValueError("Bootstrap did not yield a valid two-class sample")
    a=np.array(vals)
    return {n:np.percentile(a[:,j],[2.5,97.5]) for j,n in enumerate(names)},a

def calibration_stats(y,p):
    x=logit(np.clip(p,1e-6,1-1e-6))
    # Joint logistic recalibration intercept/slope (evaluation only, never applied).
    if np.ptp(x)<1e-12:
        return [np.nan]*6
    a=np.column_stack([np.ones(len(x)),x])
    def objective(b):
        z=a@b
        return np.mean(np.logaddexp(0,z)-y*z), a.T@(expit(z)-y)/len(y)
    result=minimize(objective,[0.,1.],jac=True,method="BFGS",options={"gtol":1e-9})
    if not result.success or not np.all(np.isfinite(result.x)):
        return [np.nan]*6
    b=result.x
    z=expit(a@b)
    try:
        se=np.sqrt(np.diag(np.linalg.inv(a.T@((z*(1-z))[:,None]*a))))
    except np.linalg.LinAlgError:
        return [np.nan]*6
    return [b[0],b[0]-1.96*se[0],b[0]+1.96*se[0],b[1],b[1]-1.96*se[1],b[1]+1.96*se[1]]

def calibration_bins(y,p):
    # Preserve original equal-frequency bins, but avoid splitting tied scores arbitrarily.
    frame=pd.DataFrame({"outcome":y,"probability":p})
    q=min(10,max(1,len(frame)//30),len(np.unique(p)))
    if q<=1:
        frame["bin"]=0
    else:
        frame["bin"]=pd.qcut(frame.probability,q=q,labels=False,duplicates="drop")
        if frame.bin.isna().all():
            frame["bin"]=0
    out=frame.groupby("bin",observed=True).agg(mean_predicted=("probability","mean"),
        events=("outcome","sum"),count=("outcome","size")).reset_index(drop=True)
    obs=out.events/out["count"]; z=1.95996398454; den=1+z*z/out["count"]
    cen=(obs+z*z/(2*out["count"]))/den
    rad=z*np.sqrt(obs*(1-obs)/out["count"]+z*z/(4*out["count"]**2))/den
    out["observed"]=obs;out["lower"]=(cen-rad).clip(0,1);out["upper"]=(cen+rad).clip(0,1)
    return out
