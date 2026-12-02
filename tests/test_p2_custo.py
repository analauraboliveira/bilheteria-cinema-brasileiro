# -*- coding: utf-8 -*-
"""Testes da tabela de custo: a contabilidade, nao o cronometro.

Nenhum destes afirma que um modelo leva tantos segundos, porque isso muda de
maquina e o teste viraria falso vermelho. O que se mede aqui e o que pode sair
errado sem quebrar nada: ajuste somado com predicao, predicao por mil calculada
sobre o tamanho errado, fracao no ajuste invertida, modelo sem hiperparametro
entrando na tabela como se fosse barato.

A fracao no ajuste e a coluna que a 4.4 le para dizer em qual ponta cada modelo
paga, entao ela tem teste nos dois extremos.
"""

import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from final import custo  # noqa: E402


class Lerdo(ClassifierMixin, BaseEstimator):
    """Estimador com os dois tempos sob controle, para o teste saber a resposta.

    Herda de BaseEstimator porque o Pipeline consulta __sklearn_tags__ antes de
    ajustar, e get_params e set_params vem de graca por nome de argumento.
    """

    def __init__(self, ajuste=0.0, predicao=0.0):
        self.ajuste, self.predicao = ajuste, predicao

    def fit(self, X, y):
        time.sleep(self.ajuste)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        time.sleep(self.predicao)
        return np.zeros(len(X), dtype=int)


def modulo_falso(estimador):
    m = types.ModuleType("falso")
    m.pipeline = lambda: Pipeline([("modelo", estimador)])
    return m


def dados(n=120):
    X = pd.DataFrame({"a": np.arange(n, dtype=float), "b": np.ones(n)})
    y = pd.Series(([0] * 3 + [1]) * (n // 4))
    return X, y


def pares(n=120, k=4):
    idx = np.arange(n)
    blocos = np.array_split(idx, k)
    return [(np.concatenate([b for j, b in enumerate(blocos) if j != i]), blocos[i])
            for i in range(k)]


class Medir(unittest.TestCase):

    def test_uma_linha_por_fold(self):
        X, y = dados()
        f = custo.medir(modulo_falso(DummyClassifier()), {}, X, y, pares(), repeticoes=1)
        self.assertEqual(len(f), 4)
        self.assertEqual(list(f["fold"]), [0, 1, 2, 3])

    def test_grava_os_tamanhos_de_cada_fold(self):
        X, y = dados()
        f = custo.medir(modulo_falso(DummyClassifier()), {}, X, y, pares(), repeticoes=1)
        for _, linha in f.iterrows():
            self.assertEqual(linha["n_treino"] + linha["n_teste"], 120)

    def test_predicao_por_mil_usa_o_tamanho_do_fold_de_teste(self):
        """Dividir pelo n errado e o erro que nao quebra nada e muda a conclusao."""
        X, y = dados()
        f = custo.medir(modulo_falso(DummyClassifier()), {}, X, y, pares(), repeticoes=1)
        for _, linha in f.iterrows():
            esperado = linha["predicao_s"] / linha["n_teste"] * 1000.0
            self.assertAlmostEqual(linha["predicao_por_mil_s"], esperado, places=12)

    def test_aplica_o_hiperparametro_ajustado(self):
        X, y = dados()
        alvo = Lerdo()
        custo.medir(modulo_falso(alvo), {"modelo__ajuste": 0.0},
                    X, y, pares(), repeticoes=1)
        self.assertEqual(alvo.ajuste, 0.0)

    def test_separa_as_duas_pontas(self):
        """Modelo que so demora no ajuste nao pode aparecer caro na predicao.

        O criterio e a razao entre as duas pontas, nao um limite em segundos:
        a chamada de predict carrega dezenas de milissegundos de overhead nesta
        maquina, e um limiar absoluto viraria vermelho que nao e defeito.
        """
        X, y = dados()
        f = custo.medir(modulo_falso(Lerdo(ajuste=0.3)), {}, X, y,
                        pares(n=120, k=2), repeticoes=1)
        self.assertGreater(f["ajuste_s"].min(), 0.25)
        self.assertGreater(f["ajuste_s"].min(), 3 * f["predicao_s"].max())

    def test_repetir_a_predicao_devolve_a_media_e_nao_a_soma(self):
        X, y = dados()
        um = custo.medir(modulo_falso(Lerdo(predicao=0.02)), {}, X, y,
                         pares(n=120, k=2), repeticoes=1)
        tres = custo.medir(modulo_falso(Lerdo(predicao=0.02)), {}, X, y,
                           pares(n=120, k=2), repeticoes=3)
        self.assertAlmostEqual(float(um["predicao_s"].mean()),
                               float(tres["predicao_s"].mean()), delta=0.01)


class Resumir(unittest.TestCase):

    def _folds(self, ajuste, predicao, n_teste=259):
        return pd.DataFrame([{"fold": i, "n_treino": 2331, "n_teste": n_teste,
                              "ajuste_s": ajuste, "predicao_s": predicao,
                              "predicao_por_mil_s": predicao / n_teste * 1000.0}
                             for i in range(10)])

    def test_media_e_desvio_das_tres_colunas(self):
        r = custo.resumir(self._folds(2.0, 0.5), "x")
        self.assertAlmostEqual(r["ajuste_s_media"], 2.0)
        self.assertAlmostEqual(r["predicao_s_media"], 0.5)
        self.assertAlmostEqual(r["ajuste_s_dp"], 0.0)

    def test_total_e_a_soma_das_duas_pontas(self):
        r = custo.resumir(self._folds(2.0, 0.5), "x")
        self.assertAlmostEqual(r["total_s_media"], 2.5)

    def test_fracao_no_ajuste_aponta_para_o_treino(self):
        """Perfil de MLP: quase tudo no ajuste."""
        r = custo.resumir(self._folds(9.0, 1.0), "mlp")
        self.assertAlmostEqual(r["fracao_no_ajuste"], 0.9)

    def test_fracao_no_ajuste_aponta_para_a_predicao(self):
        """Perfil de kNN: ajustar e guardar a base, o custo e na predicao."""
        r = custo.resumir(self._folds(0.1, 0.9), "knn")
        self.assertAlmostEqual(r["fracao_no_ajuste"], 0.1)

    def test_nao_divide_por_zero(self):
        r = custo.resumir(self._folds(0.0, 0.0), "x")
        self.assertTrue(np.isnan(r["fracao_no_ajuste"]))


class Rodar(unittest.TestCase):

    def test_modelo_sem_hiperparametro_e_pulado(self):
        """Execucao parcial nunca pode ser lida como custo baixo."""
        with tempfile.TemporaryDirectory() as pasta:
            destino = Path(pasta)
            vazio = destino / "melhores.json"
            vazio.write_text(json.dumps({}), encoding="utf-8")
            res, pulados = custo.rodar(["knn"], destino=destino, melhores=vazio)
        self.assertTrue(res.empty)
        self.assertEqual(list(pulados["modelo"]), ["knn"])
        self.assertIn("melhores.json", pulados.iloc[0]["motivo"])

    def test_modulo_inexistente_tambem_e_pulado(self):
        with tempfile.TemporaryDirectory() as pasta:
            destino = Path(pasta)
            arquivo = destino / "melhores.json"
            arquivo.write_text(json.dumps({"inventado": {}}), encoding="utf-8")
            _, pulados = custo.rodar(["inventado"], destino=destino, melhores=arquivo)
        self.assertEqual(pulados.iloc[0]["motivo"], "modulo ausente")


class Ambiente(unittest.TestCase):

    def test_registra_o_que_faz_o_numero_nao_ser_portavel(self):
        a = custo.ambiente()
        for chave in ("python", "sklearn", "plataforma", "repeticoes_predicao"):
            self.assertIn(chave, a)


if __name__ == "__main__":
    unittest.main()
