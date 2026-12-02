# -*- coding: utf-8 -*-
"""MLP, a rede neural rasa, o segundo dos oito modelos do projeto final.

O kNN nao treina: guarda a base e decide na hora da pergunta. A MLP e o oposto
exato, e e por isso que os dois andam juntos nesta parte do projeto. Ela ajusta
pesos por descida de gradiente e depois descarta a base inteira; o que sobra sao
os numeros das camadas. Um aprende por memoria, o outro por compressao.

Os dois, porem, dependem de escala pela mesma razao de fundo. No kNN uma coluna
grande domina a distancia; na MLP ela domina o gradiente, e a descida fica lenta
e enviesada na direcao dessa coluna. A diferenca e que a MLP pode compensar
parte disso ajustando o peso, enquanto o kNN nao tem como.

SOBRE O PRE-PROCESSAMENTO HERDADO
A grade de 144 da Entrega 2 escolheu a combinacao medindo com o kNN fixo em sete
vizinhos. Usar aqui a mesma escolha e uma suposicao, nao uma medicao: supoe que
o que ajuda quem mede distancia ajuda tambem quem ajusta peso. A suposicao e
plausivel pelo paragrafo acima, mas nao esta provada, e e justamente ela que a
ablacao testa, modelo a modelo. Ate la fica declarada aqui, e no relatorio.
"""

import numpy as np
from imblearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier

from e2.base import SEMENTE
from e2.espaco import ETAPAS, opcoes

# o mesmo do knn.py, e pela mesma medicao: encoding pelo alvo e padronizacao
# venceram na grade de 144 sem nenhuma derrota pareada. Aqui o encoding pelo
# alvo tem um segundo motivo: ele entrega 18 colunas onde o onehot entregaria
# mais de cem, e cada coluna a mais e uma linha inteira de pesos na camada
PRE_PROCESSAMENTO = {
    "ausentes": "mediana_moda",
    "encoding": "alvo",
    "normalizacao": "padrao",
    "reducao": "sem",
    "balanceamento": "sem",
}

# uma camada primeiro, porque o problema e tabular e o sinal forte e quase
# linear; duas para testar se orcamento e genero precisam interagir em
# profundidade. O teto de 128 vem da contagem de pesos: 128 x 18 da cerca de
# 2.300, um peso por filme de treino, e acima disso a rede decora
ARQUITETURAS = [(16,), (32,), (64,), (128,), (32, 32), (64, 32), (64, 64), (128, 64)]

# sete ordens de grandeza, de penalidade desprezivel a penalidade que achata a
# rede quase num modelo linear. A faixa e larga de proposito: com 2.331 filmes
# de treino e ate 10 mil pesos, a regularizacao e o hiperparametro que mais
# decide, e nao da para chutar onde esta o ponto
ALPHAS = [float(a) for a in np.logspace(-5, 1, 7)]

TAXAS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]

BALANCEAMENTO = ["sem", "subamostragem"]

# teto de epocas. Com parada antecipada quase nunca e alcancado; sem ela, e o
# que impede uma combinacao ruim de segurar a busca inteira
MAX_EPOCAS = 500


def pipeline():
    """Um pipeline novo, com o pre-processamento fixo e a MLP no fim.

    A semente fixa deixa o sorteio dos pesos iniciais igual entre execucoes: sem
    ela, repetir a busca daria um vencedor diferente a cada vez e nenhuma
    conclusao do relatorio seria reproduzivel.
    """
    passos = [(etapa, opcoes(etapa)[PRE_PROCESSAMENTO[etapa]]()) for etapa in ETAPAS]
    modelo = MLPClassifier(max_iter=MAX_EPOCAS, random_state=SEMENTE,
                           n_iter_no_change=10)
    return Pipeline(passos + [("modelo", modelo)])


GRADE = {
    "modelo__hidden_layer_sizes": ARQUITETURAS,
    "modelo__alpha": ALPHAS,
    "modelo__learning_rate_init": TAXAS,
    "modelo__early_stopping": [True, False],
    "balanceamento": [opcoes("balanceamento")[o]() for o in BALANCEAMENTO],
}

SORTEIOS = 25

BUSCA = {
    "estrategia": "aleatoria",
    "criterio": "roc_auc",
    "pontos": (len(ARQUITETURAS) * len(ALPHAS) * len(TAXAS) * 2 * len(BALANCEAMENTO)),
    "sorteios": SORTEIOS,
    "motivo": (
        "Aleatória, com 25 sorteios num espaço de 1.120 pontos. Exaustiva aqui custaria "
        "1.120 ajustes por fold externo, cada um com centenas de épocas, e não compraria "
        "precisão: num espaço onde poucos hiperparâmetros importam de verdade, a busca "
        "aleatória cobre melhor a faixa de cada um com o mesmo orçamento, porque não "
        "gasta repetições variando os que não importam. Vinte e cinco sorteios dão cerca "
        "de 72% de chance de cair no melhor 5% do espaço."),
}

JUSTIFICATIVA = {
    "hidden_layer_sizes": (
        "Oito arquiteturas, quatro de uma camada e quatro de duas. Uma camada vem "
        "primeiro porque o problema é tabular e o sinal mais forte, o orçamento, é quase "
        "linear no alvo; duas estão na faixa para testar se gênero e orçamento precisam "
        "interagir em profundidade. O teto de 128 unidades vem da contagem de pesos: com "
        "18 colunas de entrada, 128 unidades dão cerca de 2.300 pesos na primeira camada, "
        "um por filme de treino, e acima disso a rede tem capacidade para decorar a base."),
    "alpha": (
        "Sete valores de 1e-5 a 10, em escala logarítmica. É a penalidade L2 sobre os "
        "pesos, e com até 10 mil pesos para 2.331 filmes ela é o hiperparâmetro que mais "
        "decide entre underfitting e overfitting. A faixa vai do desprezível ao ponto em "
        "que a penalidade achata a rede quase num modelo linear, porque não há como supor "
        "de antemão onde está o compromisso; escala logarítmica porque o que importa é a "
        "ordem de grandeza, não a diferença absoluta."),
    "learning_rate_init": (
        "Cinco valores de 1e-4 a 1e-2, em torno do padrão 1e-3 do adam. Taxa alta demais "
        "faz a descida oscilar e a rede parar num ponto pior do que começou; baixa demais "
        "esbarra no teto de 500 épocas antes de convergir. Os dois extremos da faixa estão "
        "lá para que a busca mostre qual dos dois problemas este conjunto tem, em vez de "
        "só entregar um vencedor."),
    "early_stopping": (
        "Com e sem parada antecipada. Ligada, ela separa 10% do treino como validação e "
        "para quando a pontuação deixa de melhorar por 10 épocas, o que é a defesa direta "
        "contra overfitting, mas custa 10% dos dados e dentro da validação cruzada "
        "aninhada esses filmes já são poucos. Desligada, a regularização fica toda por "
        "conta do alpha. As duas estratégias disputam, em vez de uma ser escolhida no "
        "escuro."),
    "balanceamento": (
        "Sem reamostragem ou subamostragem aleatória, a mesma dupla do kNN, para que a "
        "comparação entre os dois modelos não misture efeito de modelo com efeito de "
        "balanceamento. O SMOTE ficou fora pelo mesmo motivo da Entrega 2: uma vitória "
        "contra seis derrotas, e filmes interpolados que não existem."),
    "pre_processamento": (
        "Herdado do vencedor da grade de 144, que foi medido com o kNN. É suposição "
        "declarada, não medição: supõe que o que ajuda quem mede distância ajuda também "
        "quem ajusta peso por gradiente. A ablação testa essa suposição modelo a modelo, "
        "e o relatório reporta o resultado mesmo que ele contrarie a escolha feita aqui."),
}


# na ablacao so o alpha e reajustado, e por uma razao de eixo: PCA e selecao
# mudam quantas colunas chegam a rede, e com isso quantos pesos existem para
# penalizar. O alpha casado com 18 colunas esta errado para 10. Tres valores em
# vez de sete porque o reajuste roda 12 celulas vezes 10 folds, e cada ajuste da
# MLP custa centenas de epocas; arquitetura e taxa ficam onde a busca as deixou
GRADE_ABLACAO = {"modelo__alpha": [1e-4, 1e-2, 1.0]}


def checar_grade():
    """A busca aleatoria nunca pode pedir mais sorteios do que o espaco tem.

    Se pedir, o scikit-learn troca de estrategia por conta e passa a enumerar o
    espaco inteiro, sem avisar. A busca deixaria de ser a que o relatorio
    descreve, e ninguem perceberia.
    """
    if SORTEIOS > BUSCA["pontos"]:
        raise ValueError(
            "%d sorteios num espaco de %d pontos vira busca exaustiva"
            % (SORTEIOS, BUSCA["pontos"]))
    if any(a <= 0 for a in ALPHAS) or any(t <= 0 for t in TAXAS):
        raise ValueError("alpha e taxa de aprendizado precisam ser positivos")
    return True
