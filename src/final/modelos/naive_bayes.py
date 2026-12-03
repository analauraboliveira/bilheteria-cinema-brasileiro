# -*- coding: utf-8 -*-
"""Naive Bayes gaussiano, com quantis opcionais e busca em var_smoothing."""
import numpy as np
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import QuantileTransformer

from e2.base import SEMENTE
from e2.espaco import ETAPAS, opcoes

PRE_PROCESSAMENTO = {
    "ausentes": "mediana_moda",
    "encoding": "alvo",
    "normalizacao": "sem",
    "reducao": "sem",
    "balanceamento": "sem",
}


class QuantisOpcionais(TransformerMixin, BaseEstimator):
    """Booleano serializável em melhores.json, sem guardar objetos na grade."""

    def __init__(self, ativar=False):
        self.ativar = ativar

    def fit(self, X, y=None):
        self.transformador_ = None
        if self.ativar:
            self.transformador_ = QuantileTransformer(
                n_quantiles=256, output_distribution="normal", random_state=SEMENTE)
            self.transformador_.fit(X)
        return self

    def transform(self, X):
        return self.transformador_.transform(X) if self.transformador_ is not None else X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else None


def pipeline():
    etapas = [(nome, opcoes(nome)[PRE_PROCESSAMENTO[nome]]()) for nome in ETAPAS]
    return Pipeline(etapas + [("quantis", QuantisOpcionais()), ("modelo", GaussianNB())])


SUAVIZACOES = [float(v) for v in np.logspace(-12, -6, 7)]
GRADE = {
    "modelo__var_smoothing": SUAVIZACOES,
    "quantis__ativar": [False, True],
}
BUSCA = {
    "estrategia": "grid",
    "criterio": "roc_auc",
    "pontos": 14,
    "motivo": "Compara as 14 combinações por validação cruzada interna.",
}
JUSTIFICATIVA = {
    "var_smoothing": "Sete valores entre 1e-12 e 1e-6 para estabilizar variâncias pequenas.",
    "quantis": "Com e sem quantis para avaliar o efeito da hipótese gaussiana.",
    "pre_processamento": "Imputação e encoding pelo alvo dentro do pipeline; sem reamostragem.",
}


# A ablacao liga e desliga a padronizacao, e sem este reajuste o resultado dela
# mediria outra coisa. O scikit-learn soma a suavizacao multiplicada pela MAIOR
# variancia entre as colunas, entao sem padronizar o piso vem da coluna de maior
# amplitude bruta e esmaga as colunas pequenas, enquanto com padronizacao toda
# variancia vale 1 e o piso fica uniforme. Congelar a suavizacao faria a ablacao
# chamar esse descasamento de efeito da escala. Reajustar dentro de cada celula
# e o que separa os dois.
#
# O reajuste precisa de faixa propria, mais larga que a da busca oficial, e esta
# e uma limitacao declarada da secao 4.3. A execucao oficial nunca padroniza,
# e nessa condicao a faixa de 1e-12 a 1e-6 cobre o otimo. A ablacao padroniza em
# metade das celulas, e e isso que empurra o otimo para fora da faixa: com toda
# variancia valendo 1, a suavizacao tem de ser ordens de grandeza maior para
# fazer alguma coisa. Medido nos dez folds, com a faixa oficial a referencia e a
# celula de escala escolhem o topo 1e-6 nos dez, ou seja a busca satura, e o
# efeito de escala com o PCA desligado sai -0,1034, contra -0,0055 com a faixa
# larga. Zero e o valor que a
# deducao preve, porque um classificador que estima media e variancia por coluna
# nao muda de fronteira quando a coluna e reescalada. O numero da faixa oficial
# mede o alcance da grade, nao o fator.
#
# A faixa oficial fica intacta de proposito: alargar SUAVIZACOES mudaria o
# espaco de busca que gerou melhores.json e, por tabela, os numeros ja
# publicados das secoes 4.1 e 4.2.
SUAVIZACOES_ABLACAO = [float(v) for v in np.logspace(-12, 0, 13)]
GRADE_ABLACAO = {"modelo__var_smoothing": SUAVIZACOES_ABLACAO}


def checar_grade():
    assert len(SUAVIZACOES) * 2 == BUSCA["pontos"]
    assert all(v > 0 for v in SUAVIZACOES)
    assert set(GRADE_ABLACAO) <= set(GRADE)
    return True
