# -*- coding: utf-8 -*-
"""Regressão logística para classificar o sucesso de bilheteria (P75)."""
import numpy as np
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from e2.base import SEMENTE
from e2.espaco import ETAPAS, opcoes

PRE_PROCESSAMENTO = {
    "ausentes": "mediana_moda",
    "encoding": "alvo",
    "normalizacao": "padrao",
    "reducao": "sem",
    "balanceamento": "sem",
}


def pipeline():
    etapas = [(nome, opcoes(nome)[PRE_PROCESSAMENTO[nome]]()) for nome in ETAPAS]
    modelo = LogisticRegression(solver="saga", max_iter=2500, random_state=SEMENTE)
    return Pipeline(etapas + [("modelo", modelo)])


C = [float(v) for v in np.logspace(-3, 2, 6)]
GRADE = {
    "modelo__C": C,
    "modelo__penalty": ["l1", "l2"],
    "modelo__class_weight": [None, "balanced"],
}
BUSCA = {
    "estrategia": "grid",
    "criterio": "roc_auc",
    "pontos": 24,
    "motivo": "Grade pequena, com 24 combinações; busca exaustiva por AUC.",
}
JUSTIFICATIVA = {
    "C": "0,001 a 100 em escala logarítmica: C pequeno regulariza mais.",
    "penalty": "L1 permite zerar coeficientes; L2 contrai coeficientes.",
    "class_weight": "Sem pesos ou inversamente proporcional à frequência da classe.",
    "pre_processamento": "Imputação, encoding pelo alvo e escala dentro de cada fold; sem PCA nem reamostragem.",
}


# Aqui a escala entra pela penalidade, que trata todas as colunas com o mesmo
# criterio e so e defensavel se elas estiverem na mesma escala. Sem padronizar, a
# coluna de amplitude grande ganha um peso numericamente pequeno e escapa da
# punicao, enquanto a de amplitude pequena e punida por um peso que so e grande
# na unidade dela. Quem absorve isso e o C, entao e ele que a ablacao reajusta
# dentro de cada celula; congelado, o custo de nao padronizar sai inflado.
GRADE_ABLACAO = {"modelo__C": C}


def checar_grade():
    assert len(C) * 2 * 2 == BUSCA["pontos"]
    assert all(c > 0 for c in C)
    assert set(GRADE_ABLACAO) <= set(GRADE)
    return True
