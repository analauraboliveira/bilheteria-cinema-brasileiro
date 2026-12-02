# -*- coding: utf-8 -*-
"""Boosting por gradiente com histogramas: arvores rasas em sequencia.

O bagging e a floresta treinam arvores independentes e tiram a media, o que
ataca a variancia. O boosting ataca o vies: cada arvore nova e ajustada ao
erro que as anteriores deixaram, e a previsao e a soma de todas, encolhida pela
taxa de aprendizado. Arvores pequenas somadas em sequencia aproximam uma
fronteira que nenhuma delas desenha sozinha.

A versao com histogramas agrupa cada coluna em ate 255 faixas antes de procurar
o corte. O custo do ajuste deixa de crescer com o numero de valores distintos, e
o modelo traz parada antecipada propria, que decide quantas arvores somar.
"""

from imblearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier

from e2.base import SEMENTE
from e2.espaco import ETAPAS, opcoes

# o mesmo pre-processamento nos quatro modelos de arvore
from final.modelos.arvore import PRE_PROCESSAMENTO

TAXAS = [0.02, 0.05, 0.1, 0.2]

FOLHAS_POR_ARVORE = [7, 15, 31]

FILMES_POR_FOLHA = [10, 20, 50]

L2 = [0.0, 0.1, 1.0, 10.0]

PESOS = [None, "balanced"]

# teto de arvores; quem para antes e a parada antecipada, que separa 10% do
# treino e encerra depois de 20 iteracoes sem melhora na perda
MAX_ARVORES = 500

SORTEIOS = 30


def pipeline():
    """Um pipeline novo, com o pre-processamento das arvores e o boosting no fim.

    A semente fixa a separacao da validacao da parada antecipada, a unica parte
    sorteada do ajuste.
    """
    passos = [(etapa, opcoes(etapa)[PRE_PROCESSAMENTO[etapa]]()) for etapa in ETAPAS]
    modelo = HistGradientBoostingClassifier(
        max_iter=MAX_ARVORES, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=20, random_state=SEMENTE)
    return Pipeline(passos + [("modelo", modelo)])


GRADE = {
    "modelo__learning_rate": TAXAS,
    "modelo__max_leaf_nodes": FOLHAS_POR_ARVORE,
    "modelo__min_samples_leaf": FILMES_POR_FOLHA,
    "modelo__l2_regularization": L2,
    "modelo__class_weight": PESOS,
}

BUSCA = {
    "estrategia": "aleatoria",
    "criterio": "roc_auc",
    "pontos": (len(TAXAS) * len(FOLHAS_POR_ARVORE) * len(FILMES_POR_FOLHA)
               * len(L2) * len(PESOS)),
    "sorteios": SORTEIOS,
    "motivo": (
        "Aleatória, com 30 sorteios num espaço de 288 pontos. São cinco "
        "hiperparâmetros, e no boosting poucos deles importam de verdade, em geral a "
        "taxa e o tamanho da árvore; a busca aleatória cobre a faixa de cada um sem "
        "gastar ajustes repetindo os que não mudam nada. Trinta sorteios dão cerca de "
        "78% de chance de cair entre os 5% melhores pontos do espaço."),
}

JUSTIFICATIVA = {
    "learning_rate": (
        "De 0,02 a 0,2. É quanto cada árvore nova corrige do erro das anteriores. Taxa "
        "baixa precisa de mais árvores e generaliza melhor; taxa alta converge rápido e "
        "tende a decorar. Como a parada antecipada escolhe o número de árvores, a taxa "
        "pode ser baixa sem risco de faltar iteração, até o teto de 500."),
    "max_leaf_nodes": (
        "7, 15 e 31 folhas por árvore. No boosting as árvores são rasas de propósito: "
        "cada uma só corrige um pedaço do erro. Com 7 folhas cada árvore capta "
        "interações de dois ou três atributos; 31 é o padrão do scikit-learn e o teto da "
        "faixa, porque árvores maiores tiram do boosting a vantagem de somar correções "
        "pequenas."),
    "min_samples_leaf": (
        "10, 20 e 50 filmes por folha. É o freio contra folhas que descrevem poucos "
        "filmes, que no boosting viram correções grandes em cima de ruído. 20 é o padrão; "
        "50 é cerca de 2,7% do menor treino da busca interna."),
    "l2_regularization": (
        "De 0 a 10, em ordens de grandeza. Penaliza o valor de cada folha, encolhendo as "
        "correções; com zero, o padrão, a regularização fica toda por conta da taxa, das "
        "folhas e da parada antecipada. Escala de ordem de grandeza porque o efeito da "
        "penalidade não é linear."),
    "class_weight": (
        "Sem peso ou com peso inverso à frequência. O mesmo argumento das outras três "
        "árvores: balancear sem descartar filme."),
    "pre_processamento": (
        "O mesmo da árvore, importado de arvore.py. O boosting com histogramas aceitaria "
        "ausentes e categóricas sem tratamento, mas os quatro modelos de árvore usam a "
        "mesma preparação para que a diferença entre eles seja do algoritmo; a "
        "indicadora de ausência faz explicitamente o que o tratamento nativo faria, "
        "mandar o estreante para um lado próprio do corte."),
}


def checar_grade():
    """A busca aleatoria nunca pede mais sorteios do que o espaco tem.

    Se pedir, o scikit-learn passa a enumerar o espaco inteiro sem avisar, e a
    busca deixa de ser a que o relatorio descreve.
    """
    if SORTEIOS > BUSCA["pontos"]:
        raise ValueError("%d sorteios num espaco de %d pontos vira busca exaustiva"
                         % (SORTEIOS, BUSCA["pontos"]))
    if any(t <= 0 or t > 1 for t in TAXAS):
        raise ValueError("taxa de aprendizado fora de (0, 1]")
    if any(f < 2 for f in FOLHAS_POR_ARVORE):
        raise ValueError("arvore precisa de pelo menos duas folhas")
    return True
