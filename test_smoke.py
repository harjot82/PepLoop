import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from peploop import AA,DOCK,clusters,run
rng=np.random.default_rng(123)
seq=["".join(rng.choice(list(AA),9)) for _ in range(160)]
assert clusters(["AAAAAAAAA","AAAAAAAAC","CCCCCCCCC"])["AAAAAAAAA"]==clusters(["AAAAAAAAA","AAAAAAAAC","CCCCCCCCC"])["AAAAAAAAC"]
rows=[]
for i,s in enumerate(seq):
    for allele in ["A*01:01","A*02:01"]:
        rows.append(dict(allele=allele,peptide=s,measurement_type="IC50",measurement_value=100 if i%2 else 1000,measurement_units="nM",flagged=False,self_templated=False,**{c:rng.normal() for c in DOCK}))
with tempfile.TemporaryDirectory() as t:
    r=run(pd.DataFrame(rows),Path(t)/"out",{"synthetic":True})
    assert len(r)==30
    assert (r.loc[r.split=="sequence_cluster","shared_peptides"]==0).all()
print("PASS: synthetic pipeline only; no real-data results.")
