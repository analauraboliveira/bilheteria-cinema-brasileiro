# -*- coding: utf-8 -*-
"""Bagging de arvores: a mesma arvore, treinada em reamostras e posta para votar.

Cada arvore ve uma reamostra com reposicao do treino, do mesmo tamanho ou
menor, e a previsao e a media das probabilidades. Uma arvore funda sozinha tem
vies baixo e variancia alta; a media de muitas mantem o vies e corta a
variancia, desde que os erros delas nao sejam todos o mesmo.

A diferenca para a floresta e que aqui todo no pode usar qualquer atributo.
Com isso o bagging e o ponto de comparacao que diz quanto do ganho da floresta
vem da reamostragem e quanto vem do sorteio de atributos.
"""

from imblearn.pipeline import Pipeline
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

from e2.base import SEMENTE
from e2.espaco import ETAPAS, opcoes

# o mesmo pre-processamento nos quatro modelos de arvore
from final.modelos.arvore import PRE_PROCESSAMENTO

AMOSTRAS = [0.5, 0.75, 1.0]

# fracao de colunas sorteada por arvore, nao por no: 1,0 e o bagging classico
ATRIBUTOS = [0.5, 0.75, 1.0]

FOLHAS = [1, 5, 20]

PESOS = [None, "balanced"]

# mesmo raciocinio da floresta: mais arvores nao pioram, so custam
ARVORES = 200


def pipeline():
    """Um pipeline novo, com o pre-processamento das arvores e o bagging no fim.

    A semente vai nos dois niveis: no bagging, que sorteia as reamostras, e na
    arvore base, que desempata cortes de mesmo ganho.
    """
    passos = [(etapa, opcoes(etapa)[PRE_PROCESSAMENTO[etapa]]()) for etapa in ETAPAS]
    modelo = BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEMENTE),
                               n_estimators=ARVORES, random_state=SEMENTE, n_jobs=1)
    return Pipeline(passos + [("modelo", modelo)])


GRADE = {
    "modelo__max_samples": AMOSTRAS,
    "modelo__max_features": ATRIBUTOS,
    "modelo__estimator__min_samples_leaf": FOLHAS,
    "modelo__estimator__class_weight": PESOS,
}

BUSCA = {
    "estrategia": "grid",
    "criterio": "roc_auc",
    "pontos": len(AMOSTRAS) * len(ATRIBUTOS) * len(FOLHAS) * len(PESOS),
    "motivo": (
        "Exaustiva, com 54 pontos. Três valores por eixo bastam para ver se o ganho "
        "cresce, estabiliza ou volta, e o ajuste de 200 árvores sobre cerca de 1.865 "
        "filmes é barato o bastante para não precisar sortear."),
}

JUSTIFICATIVA = {
    "max_samples": (
        "Metade, três quartos ou o treino inteiro em cada reamostra. Reamostras menores "
        "deixam as árvores mais diferentes entre si, que é de onde vem o ganho da média, "
        "ao custo de cada árvore ver menos filmes; com 25,3% de positivos, metade do "
        "treino ainda dá mais de 230 sucessos por árvore."),
    "max_features": (
        "Metade, três quartos ou todas as colunas, sorteadas uma vez por árvore. Com 1,0 "
        "é o bagging clássico; abaixo disso é o método dos subespaços aleatórios, que "
        "também descorrelaciona as árvores, mas de forma mais grosseira que a floresta, "
        "que sorteia a cada nó. Entra para separar as duas fontes de diversidade."),
    "min_samples_leaf": (
        "1, 5 e 20 filmes por folha na árvore base. O bagging pede árvores de viés baixo, "
        "então o padrão é deixar crescer; folhas maiores entram porque, com 200 árvores "
        "votando, uma probabilidade já suavizada em cada folha pode ordenar melhor os "
        "filmes, e é a ordem que a AUC mede."),
    "class_weight": (
        "Sem peso ou com peso inverso à frequência, aplicado em cada árvore base. É o "
        "balanceamento do bagging sem descartar filme, o mesmo argumento da árvore."),
    "pre_processamento": (
        "O mesmo da árvore, importado de arvore.py: mediana com indicadora, encoding pelo "
        "alvo, sem normalização, sem redução, sem reamostragem. A reamostragem com "
        "reposição do próprio bagging já age no treino de cada árvore; somar a ela uma "
        "subamostragem de classe confundiria as duas."),
}


def checar_grade():
    """Todas as fracoes em (0, 1], e nenhuma reamostra pequena demais.

    O scikit-learn aceita fracao e inteiro no mesmo parametro, e um 1 inteiro por
    engano viraria uma reamostra de um filme so.
    """
    for nome, valores in (("max_samples", AMOSTRAS), ("max_features", ATRIBUTOS)):
        for v in valores:
            if not isinstance(v, float) or not 0 < v <= 1:
                raise ValueError("%s precisa ser fracao em (0, 1]: %r" % (nome, v))
    if ARVORES < 100:
        raise ValueError("bagging com %d arvores tem variancia de media demais" % ARVORES)
    return True
