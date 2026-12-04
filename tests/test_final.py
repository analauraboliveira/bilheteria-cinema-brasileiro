# -*- coding: utf-8 -*-
"""Testes da Pessoa 1: partição, busca interna e isolamento dos dados de teste."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from imblearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from e2 import base
from final import protocolo


class TestParticaoExterna(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, _ = base.carregar_xy()
        cls.pares = base.folds(n_splits=10)

    def test_dez_folds_sem_repeticao(self):
        self.assertTrue(protocolo.checar_pares(self.pares, len(self.y)))
        testes = np.concatenate([teste for _, teste in self.pares])
        np.testing.assert_array_equal(np.sort(testes), np.arange(len(self.y)))

    def test_matrizes_somam_todos_filmes(self):
        self.assertEqual(sum(len(teste) for _, teste in self.pares), len(self.y))

    def test_particao_reprodutivel(self):
        repeticao = base.folds(n_splits=10)
        for (_, primeiro), (_, segundo) in zip(self.pares, repeticao):
            np.testing.assert_array_equal(primeiro, segundo)


class TransformacaoVigiada:
    vistos = []

    def get_params(self, deep=True):
        return {}

    def set_params(self, **parametros):
        return self

    def fit(self, X, y=None):
        self.vistos.append(set(X.index))
        return self

    def transform(self, X):
        return X

    def fit_transform(self, X, y=None, **kwargs):
        return self.fit(X, y).transform(X)


class ModuloMinimo:
    GRADE = {"modelo__C": [0.1, 1.0]}
    BUSCA = {"estrategia": "grid", "criterio": "roc_auc", "pontos": 2}
    JUSTIFICATIVA = {"C": "teste"}

    @staticmethod
    def pipeline():
        return Pipeline([("vigia", TransformacaoVigiada()),
                         ("modelo", LogisticRegression(max_iter=300))])


class TestBuscaAninhada(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        x, y = make_classification(n_samples=150, n_features=5, random_state=42)
        cls.X, cls.y = pd.DataFrame(x), pd.Series(y)
        cls.treino, cls.teste = next(
            StratifiedKFold(10, shuffle=True, random_state=42).split(cls.X, cls.y)
        )

    def test_busca_interna_nao_ve_teste_externo(self):
        TransformacaoVigiada.vistos.clear()
        protocolo.avaliar_fold("teste", ModuloMinimo(), self.X, self.y,
                               self.treino, self.teste, fold=0)
        proibidos = set(self.X.index[self.teste])
        self.assertTrue(TransformacaoVigiada.vistos)
        self.assertTrue(all(not indices & proibidos
                            for indices in TransformacaoVigiada.vistos))

    def test_matriz_soma_fold_e_roc_existe(self):
        aval = protocolo.avaliar_fold("teste", ModuloMinimo(), self.X, self.y,
                                     self.treino, self.teste, fold=0)
        matriz = aval["matriz"]
        self.assertEqual(sum(matriz[k] for k in ("vn", "fp", "fn", "vp")),
                         len(self.teste))
        self.assertTrue(aval["roc"])

    def test_busca_interna_tem_cinco_folds(self):
        busca = protocolo.busca_interna(ModuloMinimo(),
                                       self.X.iloc[self.treino],
                                       self.y.iloc[self.treino])
        self.assertEqual(busca.cv.n_splits, 5)

    def test_samplers_so_atuam_no_treino(self):
        from imblearn.under_sampling import RandomUnderSampler

        class SamplerVigiado(RandomUnderSampler):
            vistos = []

            def fit_resample(self, X, y, **kwargs):
                self.vistos.append(set(X.index))
                return super().fit_resample(X, y, **kwargs)

        SamplerVigiado.vistos.clear()

        class ComSampler(ModuloMinimo):
            @staticmethod
            def pipeline():
                return Pipeline([
                    ("balanceamento", SamplerVigiado(random_state=42)),
                    ("modelo", LogisticRegression(max_iter=300)),
                ])

        protocolo.avaliar_fold("teste", ComSampler(), self.X, self.y,
                               self.treino, self.teste, fold=0)
        proibidos = set(self.X.index[self.teste])
        self.assertTrue(SamplerVigiado.vistos)
        self.assertTrue(all(not indices & proibidos
                            for indices in SamplerVigiado.vistos))

    def test_hiperparametros_serializaveis(self):
        params = protocolo.parametros_json({
            "modelo__C": np.float64(1.0),
            "modelo__hidden_layer_sizes": (32, 16),
        })
        self.assertEqual(json.loads(json.dumps(params))["modelo__hidden_layer_sizes"],
                         [32, 16])

    def test_melhores_usam_apenas_busca_interna(self):
        linhas = [
            {"modelo": "teste", "fold": i, "auc_interna": .7,
             "parametros": '{"modelo__C": 0.1}'}
            for i in range(6)
        ] + [
            {"modelo": "teste", "fold": i, "auc_interna": .9,
             "parametros": '{"modelo__C": 1.0}'}
            for i in range(6, 10)
        ]
        self.assertEqual(protocolo.melhores_por_frequencia(linhas)["teste"],
                         {"modelo__C": 0.1})


if __name__ == "__main__":
    unittest.main()
