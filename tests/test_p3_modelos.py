# -*- coding: utf-8 -*-
"""Testes dos modulos de modelo da Pessoa 3: arvore, floresta, bagging e boosting.

O contrato e o mesmo dos outros modulos de final.modelos, e os testes dele sao
repetidos aqui para os quatro: se um deles sair diferente, o executar_final.py
quebra so na execucao oficial. Alem do contrato, o que e proprio das arvores:
nenhuma normaliza, as quatro compartilham o pre-processamento, e a semente esta
fixa onde ha sorteio.
"""

import sys
import unittest
import warnings
from pathlib import Path

from imblearn.pipeline import Pipeline
from sklearn.base import clone

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from e2 import base  # noqa: E402
from e2.espaco import ETAPAS  # noqa: E402
from final.modelos import arvore, bagging, boosting, floresta  # noqa: E402

MODULOS = [arvore, floresta, bagging, boosting]


class Contrato(unittest.TestCase):

    def test_pipeline_e_do_imblearn_e_termina_em_modelo(self):
        for m in MODULOS:
            p = m.pipeline()
            self.assertIsInstance(p, Pipeline, m.__name__)
            self.assertEqual([n for n, _ in p.steps], ETAPAS + ["modelo"], m.__name__)

    def test_cada_chamada_devolve_objetos_novos(self):
        for m in MODULOS:
            a, b = m.pipeline(), m.pipeline()
            for (_, pa), (_, pb) in zip(a.steps, b.steps):
                if pa != "passthrough":
                    self.assertIsNot(pa, pb, m.__name__)

    def test_a_grade_e_aceita_pelo_pipeline(self):
        for m in MODULOS:
            p = m.pipeline()
            for chave, valores in m.GRADE.items():
                for v in valores:
                    with self.subTest(modulo=m.__name__, chave=chave, valor=v):
                        clone(p).set_params(**{chave: v})

    def test_tem_justificativa_para_cada_hiperparametro(self):
        for m in MODULOS:
            for chave in list(m.GRADE) + ["pre_processamento"]:
                nome = chave.split("__")[-1]
                with self.subTest(modulo=m.__name__, chave=chave):
                    self.assertIn(nome, m.JUSTIFICATIVA)
                    self.assertGreater(len(m.JUSTIFICATIVA[nome]), 80)

    def test_busca_declara_estrategia_criterio_e_tamanho(self):
        for m in MODULOS:
            self.assertIn(m.BUSCA["estrategia"], ("grid", "aleatoria"), m.__name__)
            self.assertEqual(m.BUSCA["criterio"], "roc_auc", m.__name__)
            produto = 1
            for valores in m.GRADE.values():
                produto *= len(valores)
            self.assertEqual(produto, m.BUSCA["pontos"], m.__name__)

    def test_checar_grade_passa(self):
        for m in MODULOS:
            self.assertTrue(m.checar_grade(), m.__name__)


class PropriedadesDasArvores(unittest.TestCase):

    def test_nenhuma_normaliza_nem_reduz(self):
        for m in MODULOS:
            self.assertEqual(m.PRE_PROCESSAMENTO["normalizacao"], "sem", m.__name__)
            self.assertEqual(m.PRE_PROCESSAMENTO["reducao"], "sem", m.__name__)

    def test_as_quatro_compartilham_o_pre_processamento(self):
        for m in MODULOS[1:]:
            self.assertEqual(m.PRE_PROCESSAMENTO, arvore.PRE_PROCESSAMENTO, m.__name__)

    def test_a_semente_esta_fixa(self):
        for m in MODULOS:
            self.assertEqual(m.pipeline().named_steps["modelo"].random_state,
                             base.SEMENTE, m.__name__)
        arvore_base = bagging.pipeline().named_steps["modelo"].estimator
        self.assertEqual(arvore_base.random_state, base.SEMENTE)

    def test_sorteios_do_boosting_cabem_no_espaco(self):
        self.assertLess(boosting.SORTEIOS, boosting.BUSCA["pontos"])
        original = boosting.SORTEIOS
        try:
            boosting.SORTEIOS = boosting.BUSCA["pontos"] + 1
            with self.assertRaises(ValueError):
                boosting.checar_grade()
        finally:
            boosting.SORTEIOS = original

    def test_checar_grade_pega_fracao_invalida_no_bagging(self):
        original = bagging.AMOSTRAS[:]
        try:
            bagging.AMOSTRAS.append(1)
            with self.assertRaises(ValueError):
                bagging.checar_grade()
        finally:
            bagging.AMOSTRAS[:] = original

    def test_checar_grade_pega_folha_grande_demais_na_arvore(self):
        original = arvore.FOLHAS[:]
        try:
            arvore.FOLHAS.append(arvore.MENOR_TREINO)
            with self.assertRaises(ValueError):
                arvore.checar_grade()
        finally:
            arvore.FOLHAS[:] = original

    def test_ajustam_e_preveem_de_ponta_a_ponta(self):
        """Barato de proposito: o que se testa e a montagem, nao o acerto."""
        X, y, _ = base.carregar_xy()
        menores = {"modelo__n_estimators": 10}
        for m in MODULOS:
            p = m.pipeline()
            if m in (floresta, bagging):
                p.set_params(**menores)
            if m is boosting:
                p.set_params(modelo__max_iter=10)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p.fit(X.iloc[:600], y.iloc[:600])
                prob = p.predict_proba(X.iloc[600:650])
            self.assertEqual(prob.shape, (50, 2), m.__name__)


if __name__ == "__main__":
    unittest.main()
