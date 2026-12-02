# -*- coding: utf-8 -*-
"""kNN com hiperparametro ajustado, o primeiro dos oito modelos do projeto final.

Na Entrega 2 o kNN foi mantido fixo em 7 vizinhos de proposito, para que toda
diferenca entre as 144 combinacoes viesse do pre-processamento. Aqui o papel se
inverte: o pre-processamento fica no que aquela medicao escolheu e o que varia
e o modelo.

O kNN nao treina. Ele guarda a base e decide na hora da pergunta, pela classe
majoritaria entre os k filmes mais parecidos. Isso o torna o modelo mais
sensivel de todos a escala, a dimensao e a metrica de distancia, e e por isso
que ele e o que mais tem a dizer na ablacao.
"""

from imblearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier

from e2.espaco import ETAPAS, opcoes

# o vencedor da grade de 144, confirmado em 10 folds: encoding pelo alvo rende
# 0,0075 de AUC e padronizacao rende 0,0394, os dois sem nenhuma derrota pareada.
# A reducao nunca venceu em contexto nenhum, entao fica fora
PRE_PROCESSAMENTO = {
    "ausentes": "mediana_moda",
    "encoding": "alvo",
    "normalizacao": "padrao",
    "reducao": "sem",
    "balanceamento": "sem",
}

# impar evita empate na votacao binaria. O teto vem de raiz de 2331, que e o
# tamanho do treino em cada um dos 10 folds, arredondado para o impar abaixo
VIZINHOS = list(range(1, 52, 2))

BALANCEAMENTO = ["sem", "subamostragem"]


def pipeline():
    """Um pipeline novo, com o pre-processamento fixo e o kNN no fim.

    O Pipeline e o do imbalanced-learn porque so ele aceita um sampler no meio,
    e o sampler so age no ajuste: o fold de teste nunca e reamostrado.
    """
    passos = [(etapa, opcoes(etapa)[PRE_PROCESSAMENTO[etapa]]()) for etapa in ETAPAS]
    return Pipeline(passos + [("modelo", KNeighborsClassifier())])


GRADE = {
    "modelo__n_neighbors": VIZINHOS,
    "modelo__weights": ["uniform", "distance"],
    "modelo__metric": ["manhattan", "euclidean"],
    "balanceamento": [opcoes("balanceamento")[o]() for o in BALANCEAMENTO],
}

BUSCA = {
    "estrategia": "grid",
    "criterio": "roc_auc",
    "pontos": (len(VIZINHOS) * 2 * 2 * len(BALANCEAMENTO)),
    "motivo": (
        "Exaustiva porque o espaço tem 208 pontos e cada ajuste do kNN é guardar a "
        "matriz. O custo está na predição, que a busca paga uma vez por ponto; não há "
        "ganho em sortear."),
}

JUSTIFICATIVA = {
    "n_neighbors": (
        "Ímpares de 1 a 51. Ímpar evita empate na votação entre duas classes. O teto é "
        "√2.331, o tamanho do treino em cada um dos 10 folds, que é a regra usual para o "
        "limite superior. A faixa cobre os dois extremos do compromisso entre viés e "
        "variância: k = 1 decora o ruído e k = 51 apaga a classe minoritária, que são só "
        "25,3% dos filmes."),
    "weights": (
        "Uniforme ou pelo inverso da distância. Com 25,3% de positivos, uma vizinhança de "
        "sete pode trazer cinco fracassos só por prevalência, sem que nenhum deles seja "
        "realmente parecido com o filme consultado. O peso por distância é a defesa "
        "contra isso, e dá ao modelo uma probabilidade mais graduada, o que importa "
        "porque a métrica de seleção é a AUC."),
    "metric": (
        "Manhattan ou Euclidiana. Em dimensão alta a L1 degrada menos que a L2, porque a "
        "diferença entre o vizinho mais próximo e o mais distante encolhe mais devagar. "
        "Com o encoding pelo alvo chegam 18 colunas ao modelo, o que não é dimensão alta, "
        "então a expectativa é de empate; medir é mais barato que supor."),
    "balanceamento": (
        "Sem reamostragem ou subamostragem aleatória. O SMOTE ficou fora porque na grade "
        "de 144 ele teve uma vitória contra seis derrotas, e porque interpolar entre "
        "vizinhos num espaço com indicadoras produz filmes que não existem."),
    "pre_processamento": (
        "Fixo no vencedor da grade de 144, remedido em 10 folds: imputação por mediana e "
        "moda, encoding pelo alvo com +0,0075 de AUC, padronização com +0,0394, e sem "
        "redução, que não venceu em nenhum dos 48 contextos testados. A ordem das etapas "
        "é a mesma da Entrega 2, e o encoding pelo alvo usa validação cruzada interna, "
        "de modo que nenhum filme de treino é codificado com o próprio rótulo."),
}

# a subamostragem corta o treino aos filmes de sucesso mais um sorteio igual de
# fracassos, e e esse treino menor que limita o k. Quem adicionar ponto a grade
# precisa que este numero continue verdadeiro
# na ablacao o k e reajustado dentro de cada celula, e so ele. O melhor k sem
# padronizacao nao e o melhor k com: numa escala crua a distancia vira a coluna
# maior e vizinhanca grande so soma ruido. Congelar o k faria a falta de escala
# parecer pior do que e, e o numero do relatorio sairia inflado. Peso e metrica
# ficam onde a busca os deixou, porque nenhum dos quatro eixos mexe com eles
GRADE_ABLACAO = {"modelo__n_neighbors": VIZINHOS}

MENOR_TREINO_COM_SUBAMOSTRAGEM = 2 * int(0.253 * 2331)


def checar_grade():
    """Nenhum ponto da grade pede mais vizinhos do que o menor treino oferece.

    Com subamostragem o treino de cada fold cai para cerca de 1.180 filmes. Um k
    acima disso faria o scikit-learn interromper a busca inteira no meio, e a
    falha apareceria so depois de horas de execucao.
    """
    maior = max(VIZINHOS)
    if maior > MENOR_TREINO_COM_SUBAMOSTRAGEM:
        raise ValueError(
            "k maximo %d nao cabe no menor treino, de %d filmes"
            % (maior, MENOR_TREINO_COM_SUBAMOSTRAGEM))
    if any(k % 2 == 0 for k in VIZINHOS):
        raise ValueError("ha k par na grade, e isso permite empate na votacao")
    return True
