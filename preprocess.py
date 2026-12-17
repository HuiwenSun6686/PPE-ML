"""Optional conversion of the original grouped Excel exports to modelling inputs.

This preserves the original report processing rules. Supplied CSV files already contain
complete cases. The original raw Excel exports are not included in this repository.
"""
import gc
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from src.modeling import FEATURE_COLS
TARGET_PT = "PALMAR-PLANTAR ERYTHRODYSAESTHESIA SYNDROME"
GROUP_MAP = {}
def clean(s):
    s = s.astype("string").str.strip()
    return s.mask(s.str.lower().isin(["", "nan", "none", "<na>", "missing", "null"])).fillna("Missing")

def ids(s):
    return s.astype("string").str.strip().str.replace(r"^([0-9]+)\.0$", r"\1", regex=True)

def group_sheets(book):
    name_map = {s.upper():s for s in book.sheet_names}
    result = {}
    if all(t in name_map for t in ("DEMO","REAC","DRUG")):
        result["BASE"] = [name_map[t] for t in ("DEMO","REAC","DRUG")]
    prefixes = sorted({s.rsplit(".",1)[0] for s in book.sheet_names
                       if "." in s and s.rsplit(".",1)[1].upper() in ("DEMO","REAC","DRUG")})
    for prefix in prefixes:
        keys = [f"{prefix}.{t}".upper() for t in ("DEMO","REAC","DRUG")]
        if not all(k in name_map for k in keys):
            raise ValueError(f"药物组 {prefix} 缺少 DEMO/REAC/DRUG 工作表")
        result[prefix] = [name_map[k] for k in keys]
    if not result:
        raise ValueError("未检测到 DEMO/REAC/DRUG 或 药物组.DEMO/.REAC/.DRUG")
    return result

def read_cols(book, sheet, columns):
    header = pd.read_excel(book, sheet_name=sheet, nrows=0)
    lookup = {str(c).strip().lower(): c for c in header.columns}
    missing = set(columns)-set(lookup)
    if missing:
        raise ValueError(f"{sheet} 缺少列: {sorted(missing)}")
    d = pd.read_excel(book, sheet_name=sheet, usecols=[lookup[c] for c in columns],
                      dtype={lookup["primaryid"]:"string"})
    d = d.rename(columns={lookup[c]: c for c in columns})
    d["primaryid"] = ids(d["primaryid"])
    return d.loc[d["primaryid"].notna() & d["primaryid"].ne("")].copy()

def load_data(path, target, source):
    print(f"\n读取 {source}: {path}", flush=True)
    chunks, audit = [], []
    with pd.ExcelFile(path, engine="openpyxl") as book:
        for group, (ds,rs,gs) in group_sheets(book).items():
            print(f"  {group}: {ds}, {rs}, {gs}", flush=True)
            d = read_cols(book, ds, ["primaryid","age_years","weight_kg","sex"])
            r = read_cols(book, rs, ["primaryid","pt"])
            g = read_cols(book, gs, ["primaryid","role_cod","dur_group"])
            d = d.drop_duplicates("primaryid", keep="first")
            # Preserve ORIGINAL right=False cut: actual thresholds 60 and 75.
            d["age_group"] = clean(pd.cut(pd.to_numeric(d.age_years, errors="coerce"),
                [0,60,np.inf], labels=["0-60","61+"], right=False))
            d["wt_group"] = clean(pd.cut(pd.to_numeric(d.weight_kg, errors="coerce"),
                [0,75,np.inf], labels=["0-75","76+"], right=False))
            sex = clean(d.sex)
            d["sex"] = sex.str.lower().map({"male":"M","female":"F","m":"M","f":"F"}).fillna(sex)
            positive = r.loc[clean(r.pt).str.upper().eq(target.upper()),"primaryid"]
            d["target_pt"] = d.primaryid.isin(positive).astype(np.int8)
            d["drug_group"] = GROUP_MAP.get(group, group) if source=="CVARD" else group
            g = g.loc[clean(g.role_cod).str.upper().eq("PS"), ["primaryid","dur_group"]].copy()
            g["dur_group"] = clean(g.dur_group)
            g["_missing"] = g.dur_group.eq("Missing")
            g = g.sort_values(["primaryid","_missing"], kind="stable").drop_duplicates("primaryid")
            d = d.merge(g[["primaryid","dur_group"]], on="primaryid", how="left")
            for c in FEATURE_COLS:
                d[c] = clean(d[c])
            chunks.append(d[["primaryid","target_pt"]+FEATURE_COLS])
            audit.append({"Dataset":source,"Stage":"drug group before dedup","Group":group,
                          "N":len(d),"Events":int(d.target_pt.sum())})
            del d,r,g
            gc.collect()
    data = pd.concat(chunks, ignore_index=True)
    del chunks
    n0 = len(data)
    repeated = data.primaryid.duplicated(keep=False)
    conflicts = int((data.loc[repeated].groupby("primaryid").target_pt.nunique()>1).sum())
    # Same rule as original: one report, alphabetically first group.
    data = data.sort_values(["primaryid","drug_group"], kind="stable").drop_duplicates("primaryid").reset_index(drop=True)
    n1 = len(data)
    audit.append({"Dataset":source,"Stage":"duplicates removed","N":n0-n1,"Conflicting outcome IDs":conflicts})
    if conflicts:
        print(f"WARNING: {conflicts} primaryid 跨组结局不一致，沿用原脚本首组规则，请核查。",flush=True)
    for col in FEATURE_COLS:
        missing = data[col].eq("Missing")
        audit.append({"Dataset":source,"Stage":"missing feature","Group":col,"N":int(missing.sum()),
                      "Events":int(data.loc[missing,"target_pt"].sum())})
    mask = data[FEATURE_COLS].eq("Missing").any(axis=1)
    audit.append({"Dataset":source,"Stage":"complete-case excluded","N":int(mask.sum()),
                  "Events":int(data.loc[mask,"target_pt"].sum())})
    data = data.loc[~mask].reset_index(drop=True)
    audit.append({"Dataset":source,"Stage":"complete cases","N":len(data),"Events":int(data.target_pt.sum())})
    print(f"  {source}: {len(data):,} complete cases; {data.target_pt.sum():,} events",flush=True)
    if data.target_pt.nunique()!=2:
        raise ValueError(f"{source} 完整病例结局不是两个类别。检查目标PT是否与 REAC.pt 完全匹配：{target}")
    return data, audit
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faers",required=True,type=Path)
    parser.add_argument("--cvard",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for source,path in (("FAERS",args.faers),("CVARD",args.cvard)):
        d,audit=load_data(path,TARGET_PT,source)
        # Drop source report identifiers but retain the original row order used for splitting.
        d[["target_pt"]+FEATURE_COLS].to_csv(args.output/(source.lower()+"_processed.csv"),index=False)
        pd.DataFrame(audit).to_csv(args.output/(source.lower()+"_preprocessing_audit.csv"),index=False)
if __name__=="__main__":
    main()
