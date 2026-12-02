# -*- coding: utf-8 -*-
"""Floresta aleatoria: muitas arvores fundas, cada uma vendo pouco.

O bagging ja reduz a variancia da arvore treinando cada uma numa reamostra
diferente e votando. Mas se um atributo e muito melhor que os outros, todas as
arvores comecam pelo mesmo corte e erram juntas, e a media de erros parecidos
reduz pouco. A floresta acrescenta um sorteio a cada no: so uma fracao dos
atributos pode ser usada no corte. As arvores ficam piores sozinhas e menos
parecidas entre si, e a media melhora.

E o mesmo modelo que a Entrega 1 usou como instrumento de medida em
sensibilidades.py. La ele comparava versoes da base; aqui e um dos oito
candidatos, com hiperparametro ajustado.
"""

from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from e2.base import SEMENTE
from e2.espaco import ETAPAS, opcoes

# o mesmo pre-processamento nos quatro modelos de arvore
from final.modelos.arvore import PRE_PROCESSAMENTO

# depois da indicadora e do encoding pelo alvo chegam 25 colunas ao modelo: a
# raiz da 5 por no, e 0,75 ja chega a 18, perto do bagging puro, que e o outro
# extremo e tem modulo proprio
ATRIBUTOS_POR_NO = ["sqrt", 0.33, 0.5, 0.75]

FOLHAS = [1, 3, 10, 30]

PESOS = [None, "balanced", "balanced_subsample"]

# numero de arvores nao entra na busca: mais arvores nunca pioram a floresta,
# so custam mais. Com os valores padrao, a AUC em 10 folds para de subir
# entre 200 e 300 arvores
ARVORES = 300


def pipeline():
    """Um pipeline novo, com o pre-processamento das arvores e a floresta no fim.

    A semente fixa as reamostras e os sorteios de atributo: sem ela, duas
    execucoes dariam florestas diferentes. n_jobs fica em 1 porque quem paraleliza
    e a busca, e paralelismo em dois niveis so disputa os mesmos nucleos.
    """
    passos = [(etapa, opcoes(etapa)[PRE_PROCESSAMENTO[etapa]]()) for etapa in ETAPAS]
    modelo = RandomForestClassifier(n_estimators=ARVORES, random_state=SEMENTE, n_jobs=1)
    return Pipeline(passos + [("modelo", modelo)])


GRADE = {
    "modelo__max_features": ATRIBUTOS_POR_NO,
    "modelo__min_samples_leaf": FOLHAS,
    "modelo__class_weight": PESOS,
}

BUSCA = {
    "estrategia": "grid",
    "criterio": "roc_auc",
    "pontos": len(ATRIBUTOS_POR_NO) * len(FOLHAS) * len(PESOS),
    "motivo": (
        "Exaustiva, com 48 pontos. A floresta tem poucos hiperparâmetros que importam, e "
        "o principal, a fração de atributos por nó, tem efeito que não é monótono; uma "
        "grade pequena e completa mostra a curva inteira, o que a busca aleatória não "
        "garante com o mesmo número de ajustes."),
}

JUSTIFICATIVA = {
    "max_features": (
        "Raiz do número de colunas, 33%, 50% e 75% delas a cada nó. É o hiperparâmetro "
        "que separa a floresta do bagging: quanto menos atributos por nó, menos parecidas "
        "as árvores e maior o ganho da média, até o ponto em que cada árvore fica fraca "
        "demais. A raiz é o padrão da literatura para classificação; 75% chega perto do "
        "bagging puro sem repeti-lo, porque o bagging tem módulo próprio."),
    "min_samples_leaf": (
        "1, 3, 10 e 30 filmes por folha. Na floresta as árvores crescem fundas de "
        "propósito, porque a média desfaz a variância de cada uma; folha de um filme é o "
        "padrão. Folhas maiores suavizam a probabilidade que cada árvore devolve, o que "
        "pode ajudar a AUC numa classe com 25,3% de positivos. Sem max_depth na busca "
        "porque, com as árvores fundas, o tamanho da folha já é o freio que conta."),
    "class_weight": (
        "Sem peso, peso pela frequência no treino inteiro, ou pela frequência na "
        "reamostra de cada árvore. As duas versões com peso são o balanceamento da "
        "floresta sem descartar filme; a terceira corrige o caso em que a reamostra de "
        "uma árvore saiu com proporção diferente da base."),
    "pre_processamento": (
        "O mesmo da árvore, importado de arvore.py: mediana com indicadora, encoding pelo "
        "alvo, sem normalização, sem redução, sem reamostragem. Os cortes de cada árvore "
        "são paralelos aos eixos e não mudam com escala; o peso por classe substitui a "
        "reamostragem."),
}


def checar_grade():
    """Fracoes de atributo entre 0 e 1, e floresta com arvores suficientes.

    Uma fracao acima de 1 faz o scikit-learn recusar o ajuste no meio da busca.
    """
    for f in ATRIBUTOS_POR_NO:
        if not isinstance(f, str) and not 0 < f <= 1:
            raise ValueError("fracao de atributos fora de (0, 1]: %s" % f)
    if ARVORES < 100:
        raise ValueError("floresta com %d arvores tem variancia de media demais" % ARVORES)
    return True
