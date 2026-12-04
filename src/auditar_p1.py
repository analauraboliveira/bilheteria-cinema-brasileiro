import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from e2 import base,espaco
from final import oficial
from final.modelos import knn
X,y,_=base.carregar_xy()
config=knn.PRE_PROCESSAMENTO
hist=pd.read_csv("reports/e2_10fold/resultados.csv")
row=hist[hist.codigo==espaco.codigo(config)].iloc[0]
old=pd.read_csv("reports/e2_10fold/resultados_por_fold.csv")
old=old[old.id==row.id].set_index("fold")
folds=pd.read_csv("reports/e2_10fold/folds.csv").sort_values("indice")
lines=[]
for i,(tr,te) in enumerate(base.folds(n_splits=10)):
    a=espaco.construir_pipeline(config)
    b=knn.pipeline().set_params(modelo__n_neighbors=7)
    a.fit(X.iloc[tr],y.iloc[tr]); b.fit(X.iloc[tr],y.iloc[tr])
    pa=a.predict_proba(X.iloc[te])[:,1]; pb=b.predict_proba(X.iloc[te])[:,1]
    lines.append(dict(fold=i,mesma_particao=np.array_equal(te,np.flatnonzero(folds.fold.to_numpy()==i)),auc_historica=float(old.loc[i,"roc_auc"]),auc_e2=roc_auc_score(y.iloc[te],pa),auc_final=roc_auc_score(y.iloc[te],pb),probabilidades_iguais=np.array_equal(pa,pb)))
df=pd.DataFrame(lines)
print(df.to_string(index=False))
assert df.probabilidades_iguais.all()
assert df.mesma_particao.all()
df.to_csv("reports/final/diagnostico_knn.csv",index=False)
pipes,pulados=oficial.selecionados()
assert len(pipes)==8 and not pulados
for nome,p in pipes.items():
    p.fit(X.iloc[:400],y.iloc[:400])
    assert p.predict_proba(X.iloc[400:420]).shape==(20,2)
assert len(oficial.folds(n_filmes=len(y)))==10
print("Integracao: oito pipelines restaurados e ajustados")
