"""Recalculate saved benchmark metrics and leakage checks without model refits."""
from pathlib import Path
import hashlib,json,itertools
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss
root=Path(__file__).resolve().parent
res=root/"results"
manifest=json.loads((root/"sha256.json").read_text())
for name,h in manifest.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
prov=json.loads((res/"provenance.json").read_text())
assert prov["status"]=="COMPLETE"
pairs=pd.read_csv(res/"pairs.csv.gz").set_index("pair_index")
splits=pd.read_csv(res/"splits.csv.gz")
pred=pd.read_csv(res/"predictions.csv.gz",float_precision="round_trip")
metrics=pd.read_csv(res/"metrics.csv")
rank=pd.read_csv(res/"ranking_by_allele.csv")
audit=json.loads((res/"audit.json").read_text())
seeds=prov["seeds"]
modes=["random_pair","sequence_cluster"]
models=["prevalence","sequence_logistic","sequence_RF","docking_RF","combined_RF"]
keys=["split","seed","model"]
expected=set(itertools.product(modes,seeds,models))
assert pairs.index.is_unique and not pairs.duplicated(["allele","peptide"]).any()
assert pairs.peptide.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{9}").all()
assert (pairs.IC50_nM>0).all() and np.isfinite(pairs.IC50_nM).all()
assert (pairs.binder==(pairs.IC50_nM<=prov["threshold_nM"]).astype(int)).all()
assert len(pairs)==audit["unique_pairs"]
assert pairs.peptide.nunique()==audit["peptides"] and pairs.allele.nunique()==audit["alleles"]
assert pairs.binder.sum()==audit["positives"] and pairs.cluster.nunique()==audit["clusters"]
assert pairs.cluster.value_counts().max()==audit["largest_cluster_pairs"]
assert set(metrics.groupby(keys).groups)==set(pred.groupby(keys).groups)==expected
assert set(splits.groupby(["split","seed"]).groups)==set(itertools.product(modes,seeds))
assert not metrics.duplicated(keys).any()
def masks(seqs):
    return {s[:i]+"*"+s[i+1:] for s in set(seqs) for i in range(9)}
computed=[]; computed_ranks=[]; split_audit=[]
for (mode,seed),s in splits.groupby(["split","seed"]):
    assert s.pair_index.is_unique and set(s.pair_index)==set(pairs.index)
    assert (s.cluster.to_numpy()==pairs.loc[s.pair_index].cluster.to_numpy()).all()
    assert set(s.partition)=={"train","test"}
    tr=pairs.loc[s[s.partition=="train"].pair_index]; te=pairs.loc[s[s.partition=="test"].pair_index]
    shared=len(set(tr.peptide)&set(te.peptide))
    shared_masks=len(masks(tr.peptide)&masks(te.peptide))
    if mode=="sequence_cluster":
        assert shared==shared_masks==0
        assert not set(tr.cluster)&set(te.cluster)
    split_audit.append(dict(split=mode,seed=int(seed),train_pairs=len(tr),test_pairs=len(te),shared_peptides=shared,shared_one_substitution_masks=shared_masks))
    for model in models:
        p=pred[(pred.split==mode)&(pred.seed==seed)&(pred.model==model)]
        assert p.pair_index.is_unique and set(p.pair_index)==set(te.index)
        p=p.join(pairs[["binder","allele"]],on="pair_index")
        y=p.binder; score=p.p_binder
        assert score.between(0,1).all()
        if model=="prevalence": np.testing.assert_allclose(score,tr.binder.mean())
        vals=dict(AUROC=roc_auc_score(y,score),AUPRC=average_precision_score(y,score),Brier=brier_score_loss(y,score),train_n=len(tr),test_n=len(te),test_prevalence=te.binder.mean(),shared_peptides=shared)
        orig=metrics.set_index(keys).loc[(mode,seed,model)]
        np.testing.assert_allclose(list(vals.values()),orig[list(vals)].to_numpy(dtype=float),atol=1e-10,rtol=1e-9)
        computed.append(dict(split=mode,seed=seed,model=model,**vals))
        for allele,g in p.groupby("allele"):
            if len(g)<20 or g.binder.sum()==0: continue
            k=max(1,int(np.ceil(.1*len(g))))
            cutoff=np.sort(g.p_binder)[-k]
            higher=g[g.p_binder>cutoff]; tied=g[g.p_binder==cutoff]
            hits=higher.binder.sum()+(k-len(higher))*tied.binder.mean()
            computed_ranks.append(dict(split=mode,seed=seed,model=model,allele=allele,n=len(g),k=k,expected_hits=hits,precision_at_k=hits/k,enrichment=(hits/k)/g.binder.mean()))
groupkeys=keys+["allele"]
a=pd.DataFrame(computed_ranks).set_index(groupkeys).sort_index()
b=rank.set_index(groupkeys).sort_index()
assert a.index.equals(b.index)
np.testing.assert_allclose(a.to_numpy(),b[a.columns].to_numpy(),rtol=1e-9,atol=1e-10)
macro=a.groupby(keys).enrichment.mean()
saved=pd.read_csv(res/"macro_enrichment.csv").set_index(keys).enrichment.sort_index()
assert macro.index.equals(saved.index)
np.testing.assert_allclose(macro,saved,rtol=1e-9,atol=1e-10)
summary=pd.DataFrame(computed).groupby(["split","model"])[["AUROC","AUPRC","Brier"]].agg(["mean","std"])
original=pd.read_csv(res/"summary.csv",header=[0,1],index_col=[0,1])
assert summary.index.equals(original.index)
np.testing.assert_allclose(summary.to_numpy(),original.to_numpy(),rtol=1e-9,atol=1e-10)
print(json.dumps(dict(status="PASS",scope="Saved Colab outputs only; no model refits or source-data redownload.",hashes_verified=len(manifest),unique_pairs=len(pairs),benchmark_evaluations=len(metrics),prediction_rows=len(pred),ranking_rows=len(rank),split_checks=split_audit,checks=["Canonical peptide sequences and labels","No pair overlap","No exact or one-substitution sequence overlap in clustered holdouts","All prediction IDs match test partition","All 30 AUROC, AUPRC and Brier metrics recalculated","Per-allele top-10% screening enrichment and macro-averages recalculated","Summary means and sample SD recalculated"]),indent=2))
