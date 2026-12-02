# -*- coding: utf-8 -*-
"""Arvore de decisao, a base dos tres ensembles do projeto final.

A arvore parte a base com uma pergunta por vez sobre um atributo so, do tipo
"hist_distribuidora > 3,9?", escolhendo a cada no a pergunta que mais separa
sucessos de fracassos. O resultado e um conjunto de regras que se le de cima
para baixo, e e por isso que ela e o modelo desenhado na interpretabilidade.

Duas propriedades decidem o pre-processamento dela, e valem tambem para a
floresta, o bagging e o boosting, que sao feitos de arvores:
  - cada corte compara um atributo com um limiar, entao qualquer transformacao
    monotona da coluna deixa a arvore igual. Escala nao muda nada, e por isso
    nenhum dos quatro modulos normaliza;
  - o corte e paralelo aos eixos. O PCA gira os eixos e mistura atributos que a
    arvore separaria com um corte so, entao a reducao fica de fora.

O que a arvore nao tem e estabilidade: trocar uns poucos filmes do treino pode
trocar o primeiro corte e, com ele, a arvore inteira. E essa variancia que os
ensembles atacam, cada um de um jeito.
"""

from imblearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from e2.base import SEMENTE
from e2.espaco import ETAPAS, opcoes

# o mesmo para os quatro modelos de arvore, e a justificativa esta no dicionario
# JUSTIFICATIVA abaixo. Normalizacao e reducao ficam em "sem" pelas duas
# propriedades do cabecalho; o balanceamento fica em "sem" porque a arvore
# aceita peso por classe, que nao descarta filme nenhum
PRE_PROCESSAMENTO = {
    "ausentes": "mediana_indicadora",
    "encoding": "alvo",
    "normalizacao": "sem",
    "reducao": "sem",
    "balanceamento": "sem",
}

# None deixa a arvore crescer ate as folhas atingirem min_samples_leaf; os
# valores finitos cobrem do toco de dois niveis ate doze, onde uma folha ja
# descreve poucos filmes
PROFUNDIDADES = [2, 3, 4, 5, 6, 8, 10, 12, None]

FOLHAS = [1, 5, 10, 20, 50, 100]

CRITERIOS = ["gini", "entropy"]

PESOS = [None, "balanced"]

# o menor conjunto em que a arvore e ajustada: o treino de um fold externo, de
# 2.331 filmes, dividido em 5 folds internos
MENOR_TREINO = 2331 * 4 // 5


def pipeline():
    """Um pipeline novo, com o pre-processamento fixo e a arvore no fim.

    A semente fixa o desempate entre cortes de mesmo ganho, que o scikit-learn
    resolve sorteando a ordem dos atributos.
    """
    passos = [(etapa, opcoes(etapa)[PRE_PROCESSAMENTO[etapa]]()) for etapa in ETAPAS]
    return Pipeline(passos + [("modelo", DecisionTreeClassifier(random_state=SEMENTE))])


GRADE = {
    "modelo__max_depth": PROFUNDIDADES,
    "modelo__min_samples_leaf": FOLHAS,
    "modelo__criterion": CRITERIOS,
    "modelo__class_weight": PESOS,
}

BUSCA = {
    "estrategia": "grid",
    "criterio": "roc_auc",
    "pontos": len(PROFUNDIDADES) * len(FOLHAS) * len(CRITERIOS) * len(PESOS),
    "motivo": (
        "Exaustiva porque uma árvore sobre cerca de 1.865 filmes se ajusta em centésimos de "
        "segundo, e os 216 pontos vezes 5 folds internos vezes 10 externos cabem em "
        "poucos minutos. Sortear só faria sentido se o espaço não coubesse."),
}

JUSTIFICATIVA = {
    "max_depth": (
        "De 2 a 12 níveis e sem limite. É o controle direto de variância: com 2 níveis a "
        "árvore tem no máximo 4 regras e não acompanha o sinal; sem limite ela cresce até "
        "isolar filmes e decora o treino. Os valores são mais densos entre 2 e 6 porque é "
        "ali que uma árvore ainda pode ser lida, e é dessa faixa que sai a árvore "
        "desenhada na interpretabilidade."),
    "min_samples_leaf": (
        "De 1 a 100 filmes por folha. É o segundo freio, e age onde a profundidade não "
        "age: uma árvore rasa ainda pode ter uma folha com dois filmes. Com 25,3% de "
        "positivos, uma folha de 20 filmes tem em média 5 sucessos, e a probabilidade que "
        "ela devolve passa a ser uma proporção e não um 0 ou 1, o que importa para a AUC. "
        "O teto de 100 é cerca de 5% do menor treino da busca interna."),
    "criterion": (
        "Gini ou entropia, as duas medidas de impureza vistas em aula. Costumam escolher "
        "os mesmos cortes; a entropia pune um pouco mais os nós quase puros, o que pode "
        "importar numa classe minoritária. É barato medir em vez de supor."),
    "class_weight": (
        "Sem peso ou com peso inverso à frequência da classe. É o balanceamento da "
        "árvore: em vez de remover fracassos como a subamostragem, conta cada sucesso "
        "cerca de três vezes no cálculo da impureza, sem descartar filme nenhum. Fica na "
        "busca, e não fixo, porque a AUC não depende do ponto de corte e o peso pode não "
        "mudar a ordem dos filmes."),
    "pre_processamento": (
        "Imputação pela mediana com indicadora de ausência, encoding pelo alvo, sem "
        "normalização, sem redução e sem reamostragem. A indicadora entra porque a "
        "ausência dos históricos é estrutural, a entidade nunca lançou filme, e a árvore "
        "pode separar o estreante com um corte só na indicadora, em vez de tratá-lo como "
        "alguém de reputação mediana. O encoding pelo alvo põe cada nominal numa coluna, "
        "e a árvore separa as 455 distribuidoras com um limiar em vez de dezenas de "
        "dummies raras. Escala e PCA ficam de fora pelas duas propriedades dos cortes "
        "paralelos aos eixos; a ablação mede as duas mesmo assim."),
}

# na ablacao so o tamanho da folha e reajustado. A subamostragem corta o treino
# para cerca de metade, e uma folha calibrada para 2.331 filmes passa a ser
# grande demais; o one-hot tambem muda o que uma folha pequena consegue isolar.
# Congelar o valor faria esses dois fatores parecerem piores do que sao
GRADE_ABLACAO = {"modelo__min_samples_leaf": [1, 10, 50]}


def checar_grade():
    """A grade so tem valores que a arvore aceita e que o menor treino comporta.

    Uma folha maior que metade do treino impede qualquer corte, e a busca
    escolheria um toco sem avisar.
    """
    if max(FOLHAS) > MENOR_TREINO // 2:
        raise ValueError("folha de %d filmes nao cabe num treino de %d"
                         % (max(FOLHAS), MENOR_TREINO))
    if any(p is not None and p < 1 for p in PROFUNDIDADES):
        raise ValueError("profundidade precisa ser positiva")
    if set(CRITERIOS) - {"gini", "entropy", "log_loss"}:
        raise ValueError("criterio desconhecido: %s" % CRITERIOS)
    return True
