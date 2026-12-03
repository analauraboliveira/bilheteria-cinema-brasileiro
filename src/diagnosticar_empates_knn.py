import sys
import numpy as np
from sklearn.metrics import roc_auc_score
from e2 import base,espaco
from final.modelos import knn
X,y,_=base.carregar_xy()
tr,te=base.folds(n_splits=10)[6]
for alg in ("auto","brute","kd_tree","ball_tree"):
    p=espaco.construir_pipeline(knn.PRE_PROCESSAMENTO)
    p.set_params(knn__algorithm=alg)
    p.fit(X.iloc[tr],y.iloc[tr])
    z=p[:-1].transform(X.iloc[te])
    d,idx=p[-1].kneighbors(z,n_neighbors=8)
    ties=np.flatnonzero(np.isclose(d[:,6],d[:,7],rtol=1e-12,atol=1e-12))
    print(alg,roc_auc_score(y.iloc[te],p.predict_proba(X.iloc[te])[:,1]),"ties",len(ties))
    for i in ties:
        print("test",int(te[i]),"dist",d[i,6:8],"train",tr[idx[i,6:8]],"labels",y.iloc[tr[idx[i,6:8]]].tolist())
