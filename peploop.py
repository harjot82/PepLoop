"""PepLoop: benchmark peptide-HLA binding classification from public metadata."""
import hashlib, json, re, shutil, tempfile
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, roc_curve, precision_recall_curve
from sklearn.dummy import DummyClassifier
AA = "ACDEFGHIKLMNPQRSTVWY"
REPO = "kunikohunter/PepBind3D"
DOCK = ["I_sc_best","I_sc_mean","reweighted_sc_best","reweighted_sc_mean","total_score_best","total_score_mean","pep_sc_best","pep_sc_mean"]
SEEDS = [17,42,73]
THRESHOLD = 500.0  # nM IC50, operational classification cutoff
POS = ["p"+str(i) for i in range(9)]
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def curate(raw):
    need = {"allele","peptide","measurement_type","measurement_value","measurement_units","flagged","self_templated",*DOCK}
    missing = need-set(raw)
    if missing: raise ValueError(f"Missing source columns: {missing}")
    def flag(name):
        v=raw[name].astype(str).str.lower()
        if not set(v)<= {"true","false","1","0"}: raise ValueError(f"Unexpected {name} flag values")
        return v.isin(["true","1"])
    number=pd.to_numeric(raw.measurement_value,errors="coerce")
    pep=raw.peptide.astype(str).str.strip().str.upper()
    allele=raw.allele.fillna("").astype(str).str.strip()
    mask=(raw.measurement_type=="IC50")&(raw.measurement_units.astype(str).str.lower()=="nm")&(~flag("flagged"))&(~flag("self_templated"))&pep.str.fullmatch("["+AA+"]{9}")&(number>0)&np.isfinite(number)&(allele!="")
    d=raw.loc[mask,["allele","peptide",*DOCK]].copy()
    d["peptide"]=pep[mask]; d["allele"]=allele[mask]
    d["IC50_nM"]=number[mask]; d["binder"]=(d.IC50_nM<=THRESHOLD).astype(int)
    for col in DOCK: d[col]=pd.to_numeric(d[col],errors="coerce").replace([np.inf,-np.inf],np.nan)
    # Drop contradictory labels rather than average different assay responses.
    d0=len(d)
    conflict=d.groupby(["allele","peptide"]).binder.transform("nunique")>1
    d=d[~conflict]
    conflicts=int(conflict.sum()); before=len(d)
    d=d.groupby(["allele","peptide"],as_index=False)[["IC50_nM","binder",*DOCK]].median()
    d["binder"]=d.binder.astype(int)
    for i,col in enumerate(POS): d[col]=d.peptide.str[i]
    audit=dict(raw_rows=len(raw),eligible_rows=d0,conflicting_rows_removed=conflicts,duplicate_rows_collapsed=before-len(d),unique_pairs=len(d),peptides=d.peptide.nunique(),alleles=d.allele.nunique(),positives=int(d.binder.sum()))
    return d,audit
def clusters(sequences):
    """Connected components: identical or one-substitution 9mers, transitive."""
    seqs=sorted(set(sequences)); parent=list(range(len(seqs))); keys={}
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,s in enumerate(seqs):
        assert len(s)==9
        for k in range(9):
            key=s[:k]+"*"+s[k+1:]
            if key in keys: parent[root(i)]=root(keys[key])
            else: keys[key]=i
    return {s:root(i) for i,s in enumerate(seqs)}
def splits(d,mode,seed):
    idx=np.arange(len(d))
    if mode=="random_pair":
        tr,te=train_test_split(idx,test_size=.2,stratify=d.binder,random_state=seed)
    else:
        tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(idx,groups=d.cluster))
        assert not set(d.cluster.iloc[tr])&set(d.cluster.iloc[te])
        assert not set(d.peptide.iloc[tr])&set(d.peptide.iloc[te])
    assert not set(tr)&set(te)
    return tr,te
def preprocess(seq,dock):
    blocks=[]
    if seq: blocks.append(("sequence",OneHotEncoder(handle_unknown="ignore",sparse_output=False),["allele",*POS]))
    if dock: blocks.append(("scores",make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler()),DOCK))
    return ColumnTransformer(blocks)
def models(seed):
    forest=lambda: RandomForestClassifier(n_estimators=100,min_samples_leaf=3,max_features="sqrt",n_jobs=2,random_state=seed)
    return {
        "prevalence":DummyClassifier(strategy="prior"),
        "sequence_logistic":make_pipeline(preprocess(True,False),LogisticRegression(max_iter=1000,C=1)),
        "sequence_RF":make_pipeline(preprocess(True,False),forest()),
        "docking_RF":make_pipeline(preprocess(False,True),forest()),
        "combined_RF":make_pipeline(preprocess(True,True),forest())
    }
def evaluate(y,p):
    return dict(AUROC=roc_auc_score(y,p),AUPRC=average_precision_score(y,p),Brier=brier_score_loss(y,p))
def run(raw,out,source):
    out=Path(out); out.mkdir(exist_ok=False,parents=True)
    res=out/"results"; fig=out/"figures"; res.mkdir(); fig.mkdir()
    d,audit=curate(raw)
    d["cluster"]=d.peptide.map(clusters(d.peptide))
    audit["clusters"]=int(d.cluster.nunique()); audit["largest_cluster_pairs"]=int(d.cluster.value_counts().max())
    if len(d)<100 or d.binder.nunique()!=2 or d.cluster.nunique()<5: raise ValueError(f"Insufficient eligible data: {audit}")
    metrics=[]; preds=[]; assignments=[]; ranking=[]; curves=[]
    for mode in ["random_pair","sequence_cluster"]:
      for seed in SEEDS:
        tr,te=splits(d,mode,seed); train,test=d.iloc[tr],d.iloc[te]
        if train.binder.nunique()!=2 or test.binder.nunique()!=2: raise ValueError("Single-class split")
        shared=len(set(train.peptide)&set(test.peptide))
        assignments.extend(dict(split=mode,seed=seed,pair_index=int(i),partition=part,cluster=int(d.cluster.iloc[i])) for part,ix in [("train",tr),("test",te)] for i in ix)
        for name,model in models(seed).items():
          model.fit(train,train.binder)
          p=model.predict_proba(test)[:,1]
          metrics.append(dict(split=mode,seed=seed,model=name,**evaluate(test.binder,p),train_n=len(train),test_n=len(test),test_prevalence=test.binder.mean(),shared_peptides=shared))
          pp=test[["allele","peptide","binder"]].copy(); pp["p_binder"]=p; pp["pair_index"]=te
          pp["split"]=mode; pp["seed"]=seed; pp["model"]=name
          preds.append(pp[["pair_index","split","seed","model","p_binder"]])
          # Per-allele retrospective ranking at fixed 10% screening fraction.
          # Fractional expected hits at tied cutoff avoids favoring arbitrary row order.
          for allele,g in pp.groupby("allele"):
            if len(g)<20 or g.binder.sum()==0: continue
            k=max(1,int(np.ceil(.1*len(g))))
            cutoff=np.sort(g.p_binder)[-k]
            higher=g[g.p_binder>cutoff]; tied=g[g.p_binder==cutoff]
            hits=higher.binder.sum()+(k-len(higher))*tied.binder.mean()
            ranking.append(dict(split=mode,seed=seed,model=name,allele=allele,n=len(g),k=k,expected_hits=hits,precision_at_k=hits/k,enrichment=(hits/k)/g.binder.mean()))
          if mode=="sequence_cluster" and seed==SEEDS[0]:
            fpr,tpr,_=roc_curve(test.binder,p); prec,rec,_=precision_recall_curve(test.binder,p)
            curves.append((name,fpr,tpr,prec,rec))
        print(mode, seed, "train",len(train),"test",len(test),"shared peptides",shared,flush=True)
    m=pd.DataFrame(metrics); rank=pd.DataFrame(ranking); pred=pd.concat(preds,ignore_index=True)
    m.to_csv(res/"metrics.csv",index=False)
    m.groupby(["split","model"])[["AUROC","AUPRC","Brier"]].agg(["mean","std"]).to_csv(res/"summary.csv")
    rank.to_csv(res/"ranking_by_allele.csv",index=False)
    if len(rank): rank.groupby(["split","seed","model"]).enrichment.mean().reset_index().to_csv(res/"macro_enrichment.csv",index=False)
    pred.to_csv(res/"predictions.csv.gz",index=False)
    pd.DataFrame(assignments).to_csv(res/"splits.csv.gz",index=False)
    d[["allele","peptide","IC50_nM","binder","cluster"]].to_csv(res/"pairs.csv.gz",index_label="pair_index")
    for metric in ["AUROC","AUPRC","Brier"]:
        agg=m.groupby(["model","split"])[metric].agg(["mean","std"]).reset_index()
        names=list(models(SEEDS[0])); x=np.arange(len(names)); f,ax=plt.subplots(figsize=(9,5))
        for i,mode in enumerate(["random_pair","sequence_cluster"]):
            sub=agg[agg.split==mode].set_index("model").loc[names]
            ax.bar(x+(i-.5)*.36,sub["mean"],.36,yerr=sub["std"],capsize=3,label=mode)
        ax.set_xticks(x,names,rotation=20,ha="right"); ax.set_ylabel(metric);ax.legend(frameon=False); f.tight_layout(); f.savefig(fig/f"{metric}.png",dpi=250);plt.close(f)
    f,axs=plt.subplots(1,2,figsize=(10,4))
    for name,fpr,tpr,prec,rec in curves:
        axs[0].plot(fpr,tpr,label=name);axs[1].plot(rec,prec,label=name)
    axs[0].plot([0,1],[0,1],"--",color="gray");axs[0].set(xlabel="FPR",ylabel="TPR",title="ROC");axs[1].set(xlabel="Recall",ylabel="Precision",title="PR")
    axs[1].legend(fontsize=8);f.tight_layout();f.savefig(fig/"cluster_holdout_curves.png",dpi=250);plt.close(f)
    (res/"audit.json").write_text(json.dumps(audit,indent=2))
    (res/"provenance.json").write_text(json.dumps(dict(source=source,seeds=SEEDS,threshold_nM=THRESHOLD,packages={p:version(p) for p in ["numpy","pandas","scikit-learn","matplotlib"]},status="COMPLETE"),indent=2))
    (out/"sha256.json").write_text(json.dumps({str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()},indent=2))
    print(m.groupby(["split","model"])[["AUROC","AUPRC","Brier"]].mean().round(4))
    return m
def download_and_run():
    from huggingface_hub import hf_hub_download
    revision="3267c9c3a0098b4733ab4df6b9509e5939186dab"
    path=hf_hub_download(REPO,"metadata.csv",repo_type="dataset",revision=revision)
    if sha(path)!="ce4e1094099fe282f1f1b3b72f1b85e9030c7fd528df5a63f1504c8e93e764b7": raise ValueError("Metadata checksum differs from the executed benchmark.")
    out=Path(tempfile.mkdtemp(prefix="PepLoop_"))/"PepLoop_outputs"
    run(pd.read_csv(path),out,dict(repo=REPO,revision=revision,metadata_sha256=sha(path),license="CC BY 4.0",doi="10.57967/hf/10466"))
    archive=shutil.make_archive(str(out.parent/"PepLoop_outputs"),"zip",out)
    return archive
if __name__=="__main__": print(download_and_run())
