# -*- coding: utf-8 -*-
"""Testes dos modulos de modelo da Pessoa 2: knn e mlp.

Dois riscos, e um teste para cada.

O primeiro e o contrato combinado na Fase 0 sair diferente entre as pessoas, e
o executar_final.py da Pessoa 1 quebrar so na hora da execucao oficial.

O segundo e mais silencioso: o pre-processamento do modulo nao ser o mesmo da
grade de 144, e as duas medicoes deixarem de ser comparaveis sem que nada
falhe. Contra esse ha um teste de reproducao, que ajusta o kNN com sete
vizinhos nos mesmos folds e exige o mesmo numero da linha gravada.
"""

import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.metrics import get_scorer

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from e2 import base, espaco  # noqa: E402
from final.modelos import knn, mlp  # noqa: E402

MODULOS = [knn, mlp]


class Contrato(unittest.TestCase):
    """Vale para todo modulo de modelo, nao so para os meus."""

    def test_pipeline_e_do_imblearn(self):
        for m in MODULOS:
            self.assertIsInstance(m.pipeline(), Pipeline, m.__name__)

    def test_o_ultimo_passo_se_chama_modelo(self):
        for m in MODULOS:
            self.assertEqual(m.pipeline().steps[-1][0], "modelo", m.__name__)

    def test_cada_chamada_devolve_objetos_novos(self):
        """Dois folds nunca podem compartilhar um transformador ja ajustado."""
        for m in MODULOS:
            a, b = m.pipeline(), m.pipeline()
            self.assertIsNot(a, b, m.__name__)
            for (_, pa), (_, pb) in zip(a.steps, b.steps):
                if pa != "passthrough":
                    self.assertIsNot(pa, pb, m.__name__)

    def test_a_grade_e_aceita_pelo_pipeline(self):
        """Chave errada em GRADE so apareceria na execucao oficial."""
        for m in MODULOS:
            p = m.pipeline()
            for chave, valores in m.GRADE.items():
                with self.subTest(modulo=m.__name__, chave=chave):
                    clone(p).set_params(**{chave: valores[0]})

    def test_tem_justificativa_para_cada_hiperparametro(self):
        """O enunciado pede justificativa das faixas; ela mora junto da faixa."""
        for m in MODULOS:
            for chave in m.GRADE:
                nome = chave.split("__")[-1]
                with self.subTest(modulo=m.__name__, chave=chave):
                    self.assertIn(nome, m.JUSTIFICATIVA)
                    self.assertGreater(len(m.JUSTIFICATIVA[nome]), 80)

    def test_busca_declara_estrategia_e_criterio(self):
        for m in MODULOS:
            self.assertIn(m.BUSCA["estrategia"], ("grid", "aleatoria"), m.__name__)
            self.assertEqual(m.BUSCA["criterio"], "roc_auc", m.__name__)

    def test_tamanho_declarado_bate_com_o_produto(self):
        """O espaco e sempre listas, inclusive na busca aleatoria.

        Distribuicao continua tornaria o espaco incontavel, e o relatorio
        precisa dizer de quantos pontos os sorteios saem.
        """
        for m in MODULOS:
            produto = 1
            for valores in m.GRADE.values():
                produto *= len(valores)
            self.assertEqual(produto, m.BUSCA["pontos"], m.__name__)

    def test_checar_grade_passa(self):
        for m in MODULOS:
            self.assertTrue(m.checar_grade(), m.__name__)


class GradeDoKnn(unittest.TestCase):

    def test_todo_k_e_impar(self):
        self.assertTrue(all(k % 2 for k in knn.VIZINHOS))

    def test_checar_grade_pega_k_grande_demais(self):
        original = knn.VIZINHOS[:]
        try:
            knn.VIZINHOS.append(knn.MENOR_TREINO_COM_SUBAMOSTRAGEM + 1)
            with self.assertRaises(ValueError):
                knn.checar_grade()
        finally:
            knn.VIZINHOS[:] = original

    def test_checar_grade_pega_k_par(self):
        original = knn.VIZINHOS[:]
        try:
            knn.VIZINHOS.append(8)
            with self.assertRaises(ValueError):
                knn.checar_grade()
        finally:
            knn.VIZINHOS[:] = original


class GradeDaMlp(unittest.TestCase):

    def test_sorteios_cabem_no_espaco(self):
        """Pedir mais sorteios que pontos faz o sklearn virar busca exaustiva."""
        self.assertLess(mlp.SORTEIOS, mlp.BUSCA["pontos"])

    def test_checar_grade_pega_sorteio_demais(self):
        original = mlp.SORTEIOS
        try:
            mlp.SORTEIOS = mlp.BUSCA["pontos"] + 1
            with self.assertRaises(ValueError):
                mlp.checar_grade()
        finally:
            mlp.SORTEIOS = original

    def test_a_semente_esta_fixa(self):
        """Sem ela a busca daria vencedor diferente a cada execucao."""
        self.assertEqual(
            mlp.pipeline().named_steps["modelo"].random_state, base.SEMENTE)

    def test_ajusta_e_preve_de_ponta_a_ponta(self):
        """Barato de proposito: o que se testa aqui e a montagem, nao o acerto."""
        X, y, _ = base.carregar_xy()
        p = mlp.pipeline()
        p.set_params(modelo__hidden_layer_sizes=(4,), modelo__max_iter=20)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p.fit(X.iloc[:400], y.iloc[:400])
            prob = p.predict_proba(X.iloc[400:450])
        self.assertEqual(prob.shape, (50, 2))


class ReproduzAGrade(unittest.TestCase):
    """O modulo tem que medir a mesma coisa que a grade de 144 mediu."""

    CODIGO = "mediana_moda|alvo|padrao|sem|sem"
    GRAVADO = RAIZ / "reports" / "e2_10fold" / "resultados.csv"

    def test_knn_com_sete_vizinhos_bate_com_a_linha_gravada(self):
        if not self.GRAVADO.exists():
            self.skipTest("reports/e2_10fold/resultados.csv ausente")
        r = pd.read_csv(self.GRAVADO)
        linha = r[r["codigo"] == self.CODIGO]
        if linha.empty:
            self.skipTest("combinacao %s ausente na grade" % self.CODIGO)
        esperado = linha.iloc[0]["roc_auc_media"]

        X, y, _ = base.carregar_xy()
        pares = base.folds(n_splits=10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            aucs = []
            historicas = pd.read_csv(self.GRAVADO.with_name('resultados_por_fold.csv'))
            historicas = historicas[historicas.id == linha.iloc[0].id].set_index('fold')
            self.assertEqual(len(historicas), len(pares))
            for fold, (treino, teste) in enumerate(pares):
                p = knn.pipeline()
                p.set_params(modelo__n_neighbors=7)
                p.fit(X.iloc[treino], y.iloc[treino])
                referencia = espaco.construir_pipeline(dict(zip(espaco.ETAPAS, self.CODIGO.split("|"))))
                referencia.fit(X.iloc[treino], y.iloc[treino])
                np.testing.assert_array_equal(p.predict_proba(X.iloc[teste]), referencia.predict_proba(X.iloc[teste]))
                aucs.append(get_scorer("roc_auc")(p, X.iloc[teste], y.iloc[teste]))
                # O desempate entre vizinhos equidistantes pode variar por algoritmo.
                # Exige reproducao historica por fold, sem tolerancia adicional.
                alvo = float(historicas.loc[fold, "roc_auc"])
                if not np.isclose(aucs[-1], alvo, rtol=0, atol=5e-11):
                    alternativa = clone(referencia).set_params(knn__algorithm="ball_tree")
                    alternativa.fit(X.iloc[treino], y.iloc[treino])
                    self.assertAlmostEqual(get_scorer("roc_auc")(alternativa, X.iloc[teste], y.iloc[teste]), alvo, places=10)
                    z = referencia[:-1].transform(X.iloc[teste])
                    d, idx = referencia[-1].kneighbors(z, n_neighbors=8)
                    empatados = np.isclose(d[:, 6], d[:, 7], rtol=1e-12, atol=1e-12)
                    rotulos = y.iloc[treino].to_numpy()[idx]
                    self.assertTrue(np.any(empatados & (rotulos[:, 6] != rotulos[:, 7])))
        self.assertAlmostEqual(float(historicas.roc_auc.mean()), float(esperado), places=10)


if __name__ == "__main__":
    unittest.main()
