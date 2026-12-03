import json
from pathlib import Path
import pandas as pd
import numpy as np
import sys
root=Path(sys.argv[1])
models=sorted(root.glob("final-*"))
assert len(models)==8
for rodada in ("final","final_repeticao"):
    out=Path("reports")/rodada
    out.mkdir(parents=True,exist_ok=True)
    dirs=[p/rodada for p in models]
    for name in ("folds.csv","ambiente.json"):
        (out/name).write_bytes((dirs[0]/name).read_bytes())
    for d in dirs:
        assert (d/"folds.csv").read_bytes()==(out/"folds.csv").read_bytes()
    melhores={}
    for d in dirs:
        melhores.update(json.loads((d/"melhores.json").read_text()))
    assert len(melhores)==8
    (out/"melhores.json").write_text(json.dumps(melhores,indent=2,ensure_ascii=False)+"\n")
    for name in ("resultados.csv","resultados_por_fold.csv","resultados_folds.csv","matrizes_confusao.csv","roc_por_fold.csv","hiperparametros.csv","coeficientes_logistica.csv"):
        frames=[pd.read_csv(d/name) for d in dirs if (d/name).exists()]
        pd.concat(frames,ignore_index=True).to_csv(out/name,index=False)
    f=pd.read_csv(out/"resultados_por_fold.csv")
    assert len(f)==80 and (f.groupby("modelo").fold.nunique()==10).all()
    m=pd.read_csv(out/"matrizes_confusao.csv")
    assert (m.groupby("modelo")[["vn","fp","fn","vp"]].sum().sum(axis=1)==2590).all()
    print(rodada, len(f), "folds")
for name in ("folds.csv","resultados_por_fold.csv","matrizes_confusao.csv","roc_por_fold.csv","hiperparametros.csv","coeficientes_logistica.csv"):
    a,b=[pd.read_csv(Path("reports")/r/name) for r in ("final","final_repeticao")]
    cols=[c for c in a if not c.startswith("tempo_")]
    pd.testing.assert_frame_equal(a[cols],b[cols],rtol=1e-8,atol=1e-10)
assert (Path("reports/final/melhores.json").read_bytes()==Path("reports/final_repeticao/melhores.json").read_bytes())
print("Consolidacao e reproducibilidade verificadas")
