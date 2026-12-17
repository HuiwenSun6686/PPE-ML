"""Grouped, tree-path-dependent SHAP on the raw LightGBM log-odds scale.

The original revision calculated path-dependent Shapley values from the trained
LightGBM tree text and training path counts, then summed one-hot contributions
within each original feature. The numerical routine below retains that method.
"""
import re
import numpy as np
import pandas as pd
from scipy.special import expit
from .modeling import FEATURE_COLS


def tree_path_shap(model_text, X):
    if 'objective=binary sigmoid:1' not in model_text:
        raise ValueError("Expected a binary LightGBM model with sigmoid=1.")
    blocks = re.split(r'\nTree=\d+\n',model_text.split('end of trees')[0])[1:]
    if not blocks:
        raise ValueError("No trees found in the model text.")
    if not np.isfinite(X).all() or not np.isin(X, [0,1]).all():
        raise ValueError("Expected finite binary one-hot inputs.")
    phi=np.zeros(X.shape,float)
    score=np.zeros(len(X))
    base=0.
    quad={}
    def nodes(k):
        if k not in quad:
            z,w=np.polynomial.legendre.leggauss(max(1,(k+1)//2))
            quad[k]=((z+1)/2,w/2)
        return quad[k]
    for ti,b in enumerate(blocks):
        vals={a.split('=',1)[0]:a.split('=',1)[1] for a in b.splitlines() if '=' in a}
        def arr(k,t=float): return np.fromstring(vals[k],sep=' ',dtype=t)
        assert vals['num_cat']=='0' and vals['is_linear']=='0'
        split=arr('split_feature',int); threshold=arr('threshold')
        decision=arr('decision_type',int); left_child=arr('left_child',int); right_child=arr('right_child',int)
        leaves=arr('leaf_value'); lc=arr('leaf_count'); ic=arr('internal_count')
        assert np.all((decision&1)==0)
        def count(n): return ic[n] if n>=0 else lc[-n-1]
        def visit(n,qs,allowed):
            nonlocal base
            if n<0:
                value=leaves[-n-1]; idx=list(qs)
                q=np.array([qs[j] for j in idx])
                I=np.array([allowed[j] for j in idx],dtype=float)
                assert np.all(q>0)
                if not idx:
                    score[:] += value
                    base += value
                    return
                score[:] += value*I.prod(axis=0)
                base += value*q.prod()
                k=len(idx)
                t,w=nodes(k); s=np.zeros_like(I)
                for a,b in zip(t,w):
                    factor=(1-a)*q[:,None]+a*I
                    product=factor.prod(axis=0)
                    s += b*product[None,:]/factor
                phi[:,idx] += (value*(I-q[:,None])*s).T
                return
            j=int(split[n]); left=X[:,j]<=threshold[n]
            for child,mask in [(left_child[n],left),(right_child[n],~left)]:
                frac=count(child)/count(n)
                qq=qs.copy(); aa=allowed.copy()
                qq[j]=qq.get(j,1.)*frac
                aa[j]=aa.get(j,np.ones(len(X),dtype=bool)) & mask
                visit(int(child),qq,aa)
        visit(0,{}, {})
        if (ti+1)%100==0: print(f"SHAP: {ti+1}/{len(blocks)} trees",flush=True)
    if np.max(np.abs(base+phi.sum(axis=1)-score))>=1e-9:
        raise RuntimeError("SHAP additivity check failed.")
    return phi,base,score


def grouped_shap(model_text, categories, cohorts, probabilities):
    """Compute exact Shapley values for unique profiles; restore full report order."""
    profiles=pd.concat([d[FEATURE_COLS] for d in cohorts.values()],ignore_index=True).drop_duplicates().reset_index(drop=True)
    terms=[(c,str(v)) for c,levels in zip(FEATURE_COLS,categories) for v in levels[1:]]
    X=np.column_stack([profiles[c].astype(str).eq(v).to_numpy(dtype=np.int8) for c,v in terms])
    phi,base,score=tree_path_shap(model_text,X)
    for c in FEATURE_COLS:
        profiles["SHAP_"+c]=phi[:,[i for i,(f,_) in enumerate(terms) if f==c]].sum(axis=1)
    profiles["base_log_odds"]=base
    profiles["raw_log_odds"]=score
    profiles["reconstructed_probability"]=expit(score)
    outputs={}; rankings=[]; checks=[]
    scols=["SHAP_"+c for c in FEATURE_COLS]
    for name,d in cohorts.items():
        out=d[["row_id","target_pt"]+FEATURE_COLS].merge(profiles,on=FEATURE_COLS,how="left",sort=False,validate="many_to_one")
        if not np.array_equal(out.row_id.to_numpy(),d.row_id.to_numpy()):
            raise RuntimeError("Row order changed in SHAP merge.")
        p=np.asarray(probabilities[name])
        err=float(np.max(np.abs(out.reconstructed_probability-p)))
        add=float(np.max(np.abs(out.base_log_odds+out[scols].sum(axis=1)-out.raw_log_odds)))
        if err>=1e-8 or add>=1e-9:
            raise RuntimeError(f"{name}: SHAP prediction or additivity check failed ({err=}, {add=}).")
        outputs[name]=out
        rankings.append(pd.DataFrame({"Dataset":name,"Feature":FEATURE_COLS,"Mean_abs_SHAP":out[scols].abs().mean().to_numpy()}).sort_values("Mean_abs_SHAP",ascending=False))
        checks.append({"Dataset":name,"Reports":len(out),"Max_abs_probability_error":err,"Max_abs_additivity_error":add})
    return outputs,pd.concat(rankings,ignore_index=True),pd.DataFrame(checks)
