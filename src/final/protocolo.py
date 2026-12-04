# -*- coding: utf-8 -*-
"""Protocolo aninhado: 10 folds externos, 5 internos e AUC na seleção.

O fold externo é utilizado exclusivamente na avaliação. Imputação, encoding,
normalização, redução e balanceamento são ajustados pelo pipeline nos treinos.
"""
import json
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from e2.base import SEMENTE

METRICAS = ("accuracy", "f1", "precision", "recall", "roc_auc", "average_precision")


def checar_pares(pares, quantidade):
    if len(pares) != 10:
        raise ValueError("O protocolo exige exatamente 10 folds externos")
    vezes = np.zeros(quantidade, dtype=int)
    universo = set(range(quantidade))
    for treino, teste in pares:
        t, v = set(map(int, treino)), set(map(int, teste))
        if not t or not v or t & v or t | v != universo:
            raise ValueError("Treino e teste incompletos ou sobrepostos")
        vezes[list(v)] += 1
    if not np.all(vezes == 1):
        raise ValueError("Cada filme deve aparecer uma única vez como teste")
    return True


def busca_interna(modulo, Xtreino, ytreino, n_jobs=1):
    opcao = modulo.BUSCA
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    comum = dict(estimator=modulo.pipeline(), scoring="roc_auc", cv=cv,
                 n_jobs=n_jobs, refit=True, error_score="raise",
                 return_train_score=False)
    if opcao["estrategia"] == "grid":
        return GridSearchCV(param_grid=modulo.GRADE, **comum)
    if opcao["estrategia"] in ("aleatoria", "random", "randomizada"):
        return RandomizedSearchCV(param_distributions=modulo.GRADE,
                                  n_iter=opcao["sorteios"], random_state=SEMENTE,
                                  **comum)
    raise ValueError("Estratégia de busca desconhecida: %s" % opcao["estrategia"])


def valor_json(valor):
    if isinstance(valor, np.generic):
        return valor.item()
    if isinstance(valor, tuple):
        return [valor_json(v) for v in valor]
    if isinstance(valor, list):
        return [valor_json(v) for v in valor]
    if isinstance(valor, (str, int, float, bool)) or valor is None:
        return valor
    return repr(valor)


def parametros_json(parametros):
    return {k: valor_json(v) for k, v in sorted(parametros.items())}


def pontuacoes(modelo, X, y):
    inicio = time.perf_counter()
    pred = modelo.predict(X)
    if hasattr(modelo, "predict_proba"):
        escore = modelo.predict_proba(X)[:, 1]
    else:
        escore = modelo.decision_function(X)
    duracao = time.perf_counter() - inicio
    y = np.asarray(y, dtype=int)
    metricas = {
        "accuracy": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, escore),
        "average_precision": average_precision_score(y, escore),
    }
    return pred, escore, duracao, metricas


def avaliar_fold(nome, modulo, X, y, treino, teste, fold, n_jobs=1):
    treino = np.asarray(treino, dtype=int)
    teste = np.asarray(teste, dtype=int)
    if set(treino) & set(teste):
        raise ValueError("Vazamento: teste externo no treino")
    Xtr, ytr = X.iloc[treino], y.iloc[treino]
    Xte, yte = X.iloc[teste], y.iloc[teste]
    busca = busca_interna(modulo, Xtr, ytr, n_jobs=n_jobs)
    inicio = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        busca.fit(Xtr, ytr)
    tempo_busca = time.perf_counter() - inicio
    melhor = busca.best_estimator_
    pred, escore, tempo_pred, metricas = pontuacoes(melhor, Xte, yte)
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(yte, escore)
    params = parametros_json(busca.best_params_)
    resultado = dict(
        modelo=nome, fold=int(fold), n_treino=len(treino), n_teste=len(teste),
        auc_interna=float(busca.best_score_), tempo_busca_s=float(tempo_busca),
        tempo_ajuste_s=float(busca.refit_time_), tempo_predicao_s=float(tempo_pred),
        tempo_total_s=float(tempo_busca + tempo_pred), **metricas,
    )
    matriz = dict(modelo=nome, fold=int(fold), vn=int(tn), fp=int(fp),
                  fn=int(fn), vp=int(tp))
    roc = [dict(modelo=nome, fold=int(fold), fpr=float(a), tpr=float(b))
           for a, b in zip(fpr, tpr)]
    hiper = dict(modelo=nome, fold=int(fold), auc_interna=float(busca.best_score_),
                 parametros=json.dumps(params, ensure_ascii=False, sort_keys=True))
    coeficientes = []
    if nome == "logistica":
        valores = melhor.named_steps["modelo"].coef_[0]
        try:
            nomes = melhor.named_steps["encoding"].get_feature_names_out()
        except (AttributeError, ValueError):
            nomes = ["coluna_%d" % i for i in range(len(valores))]
        if len(nomes) != len(valores):
            nomes = ["coluna_%d" % i for i in range(len(valores))]
        coeficientes = [
            dict(modelo=nome, fold=int(fold), atributo=str(coluna),
                 coeficiente=float(coef))
            for coluna, coef in zip(nomes, valores)
        ]
    return dict(resultado=resultado, matriz=matriz, roc=roc, hiper=hiper,
                coeficientes=coeficientes, parametros=params)


def resumir(resultados):
    tabela = pd.DataFrame(resultados)
    colunas = ["modelo", "folds"] + [
        "%s_%s" % (metrica, tipo)
        for metrica in METRICAS for tipo in ("media", "dp")
    ]
    if tabela.empty:
        return pd.DataFrame(columns=colunas)
    linhas = []
    for nome, grupo in tabela.groupby("modelo", sort=True):
        if len(grupo) != 10 or set(grupo["fold"]) != set(range(10)):
            continue
        linha = {"modelo": nome, "folds": 10}
        for metrica in METRICAS:
            linha[metrica + "_media"] = float(grupo[metrica].mean())
            linha[metrica + "_dp"] = float(grupo[metrica].std(ddof=1))
        for tempo in ("tempo_busca_s", "tempo_ajuste_s",
                      "tempo_predicao_s", "tempo_total_s"):
            linha[tempo] = float(grupo[tempo].sum())
        linhas.append(linha)
    return pd.DataFrame(linhas)


def melhores_por_frequencia(hiperparametros):
    """O parâmetro modal dos 10 treinos internos, sem consultar AUC externa."""
    if not hiperparametros:
        return {}
    dados = pd.DataFrame(hiperparametros)
    resultado = {}
    for nome, grupo in dados.groupby("modelo"):
        if len(grupo) != 10 or set(grupo["fold"]) != set(range(10)):
            continue
        contagem = Counter(grupo["parametros"])
        ranking = sorted(
            contagem,
            key=lambda p: (-contagem[p],
                           -float(grupo.loc[grupo["parametros"] == p,
                                            "auc_interna"].mean()), p),
        )
        resultado[nome] = json.loads(ranking[0])
    return resultado
