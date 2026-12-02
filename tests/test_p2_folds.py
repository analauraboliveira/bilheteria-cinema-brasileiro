# -*- coding: utf-8 -*-
"""Testes da mudanca de parametro da Pessoa 2: n_splits e destino em base.folds().

O risco desta mudanca nao e ela falhar - e ela mexer calada na particao de 5
folds, que e o que o relatorio da Entrega 2 entregue reporta. O teste principal
aqui e de regressao: folds() sem argumento tem que reproduzir, indice a indice,
o reports/e2/folds.csv que foi commitado antes da mudanca.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from e2 import base  # noqa: E402


class ParticaoDeCincoNaoMudou(unittest.TestCase):
    """A E2 ja foi entregue; a particao dela e congelada."""

    def test_reproduz_o_folds_csv_oficial(self):
        oficial = RAIZ / "reports" / "e2" / "folds.csv"
        if not oficial.exists():
            self.skipTest("reports/e2/folds.csv ausente")
        esperado = pd.read_csv(oficial)
        pares = base.folds()
        obtido = np.empty(len(esperado), dtype=int)
        for i, (_, teste) in enumerate(pares):
            obtido[teste] = i
        np.testing.assert_array_equal(obtido, esperado["fold"].to_numpy())

    def test_o_padrao_continua_cinco(self):
        self.assertEqual(len(base.folds()), 5)


class ParticaoDeDez(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.pares = base.folds(n_splits=10)
        _, cls.y, _ = base.carregar_xy()

    def test_sao_dez(self):
        self.assertEqual(len(self.pares), 10)

    def test_cada_filme_e_teste_exatamente_uma_vez(self):
        """Se falhar, a matriz de confusao media nao soma o total de filmes."""
        vezes = np.zeros(len(self.y), dtype=int)
        for _, teste in self.pares:
            vezes[teste] += 1
        self.assertTrue((vezes == 1).all())

    def test_treino_e_teste_nunca_se_cruzam(self):
        for treino, teste in self.pares:
            self.assertEqual(len(set(treino) & set(teste)), 0)

    def test_estratificado(self):
        """Cada fold guarda a prevalencia da base, com folga de 2 pontos.

        Sem isso, a variacao entre folds mediria o sorteio em vez do modelo.
        """
        geral = self.y.mean()
        for _, teste in self.pares:
            self.assertAlmostEqual(self.y.iloc[teste].mean(), geral, delta=0.02)

    def test_repete_entre_chamadas(self):
        de_novo = base.folds(n_splits=10)
        for (_, a), (_, b) in zip(self.pares, de_novo):
            np.testing.assert_array_equal(a, b)

    def test_dez_folds_nao_sao_a_particao_de_cinco(self):
        """Guarda contra n_splits ser aceito e ignorado."""
        self.assertNotEqual(len(base.folds(n_splits=10)), len(base.folds()))


class Destino(unittest.TestCase):

    def test_grava_onde_mandaram_e_nao_na_pasta_oficial(self):
        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / "e2_10fold"
            base.folds(gravar=True, n_splits=10, destino=destino)
            escrito = pd.read_csv(destino / "folds.csv")
            self.assertEqual(sorted(escrito["fold"].unique()), list(range(10)))
            self.assertEqual(len(escrito), len(base.carregar_xy()[1]))


if __name__ == "__main__":
    unittest.main()
