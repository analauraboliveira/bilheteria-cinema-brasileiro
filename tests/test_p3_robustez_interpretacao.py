# -*- coding: utf-8 -*-
"""Testes da leitura oficial, da interpretabilidade e das figuras da Pessoa 3.

Tudo roda sobre arquivos sinteticos em pasta temporaria. O que precisa estar
certo nao e o numero da execucao oficial, e sim a conta: um fold lido fora de
ordem, uma dummy atribuida ao atributo errado ou uma matriz media feita sobre
bases diferentes produzem figura que parece certa e mostra outra coisa.
"""

import json
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import figuras_final as ff  # noqa: E402
import interpretar_final as itp  # noqa: E402
from e2 import base  # noqa: E402
from e2.espaco import ETAPAS, opcoes  # noqa: E402
from final import oficial  # noqa: E402


def logistica(encoding):
    """Uma logistica montada com as etapas da E2, so para os testes de coeficiente."""
    config = {"ausentes": "mediana_indicadora", "encoding": encoding,
              "normalizacao": "padrao", "reducao": "sem", "balanceamento": "sem"}
    passos = [(e, opcoes(e)[config[e]]()) for e in ETAPAS]
    return Pipeline(passos + [("modelo", LogisticRegression(max_iter=2000))])


class LeituraOficial(unittest.TestCase):

    def setUp(self):
        self.pasta = Path(tempfile.mkdtemp())

    def test_folds_voltam_na_ordem_e_cobrem_a_base(self):
        fold = np.array([2, 0, 1, 0, 2, 1, 1, 0, 2])
        pd.DataFrame({"indice": np.arange(9)[::-1], "fold": fold[::-1]}).to_csv(
            self.pasta / "folds.csv", index=False)
        pares = oficial.folds(self.pasta / "folds.csv", n_filmes=9)
        self.assertEqual(len(pares), 3)
        for f, (treino, teste) in enumerate(pares):
            self.assertTrue((fold[teste] == f).all())
            self.assertFalse(set(treino) & set(teste))
        self.assertEqual(sorted(np.concatenate([t for _, t in pares])), list(range(9)))

    def test_folds_recusa_base_de_outro_tamanho(self):
        pd.DataFrame({"indice": range(5), "fold": [0, 1, 0, 1, 0]}).to_csv(
            self.pasta / "folds.csv", index=False)
        with self.assertRaises(ValueError):
            oficial.folds(self.pasta / "folds.csv", n_filmes=6)

    def test_arquivo_ausente_e_erro_proprio(self):
        with self.assertRaises(oficial.FaltaArquivo):
            oficial.melhores(self.pasta / "melhores.json")

    def test_melhores_desfaz_o_que_o_json_perde(self):
        caminho = self.pasta / "melhores.json"
        caminho.write_text(json.dumps({
            "arvore": {"modelo__max_depth": 4, "balanceamento": "subamostragem"},
            "floresta": {"balanceamento": "passthrough"},
            "modulo_que_nao_existe": {}}))
        pipelines, pulados = oficial.selecionados(caminho=caminho)
        self.assertEqual(pipelines["arvore"].named_steps["modelo"].max_depth, 4)
        self.assertTrue(hasattr(pipelines["arvore"].named_steps["balanceamento"],
                                "fit_resample"))
        self.assertEqual(pipelines["floresta"].named_steps["balanceamento"], "passthrough")
        motivos = {p["modelo"]: p["motivo"] for p in pulados}
        self.assertEqual(motivos["modulo_que_nao_existe"], "modulo ausente")
        self.assertIn("bagging", motivos)

    def test_lista_vira_tupla(self):
        self.assertEqual(oficial._valor("modelo__hidden_layer_sizes", [32, 16]), (32, 16))


class AtributoDeCadaColuna(unittest.TestCase):

    def test_prefixos_indicadora_e_dummy(self):
        self.assertEqual(itp.atributo_de("remainder__ano"), "ano")
        self.assertEqual(itp.atributo_de("remainder__missingindicator_hist_diretor"),
                         "hist_diretor")
        self.assertEqual(itp.atributo_de("nom__genero_Ficção"), "genero")
        self.assertEqual(itp.atributo_de("nom__uf_maj_infrequent_sklearn"), "uf_maj")
        self.assertEqual(itp.atributo_de("ord__porte_da_distribuidora"),
                         "porte_da_distribuidora")

    def test_componente_de_pca_e_erro(self):
        with self.assertRaises(ValueError):
            itp.atributo_de("pca0")


class Coeficientes(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        X, y, _ = base.carregar_xy()
        cls.X, cls.y = X.iloc[:800], y.iloc[:800]

    def ajusta(self, encoding):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return logistica(encoding).fit(self.X, self.y)

    def test_todo_atributo_recebe_coeficiente_nos_dois_encodings(self):
        for encoding in ("alvo", "onehot"):
            with self.subTest(encoding=encoding):
                modelo = self.ajusta(encoding)
                tabela = itp.coeficientes_por_atributo(modelo, self.X.columns)
                self.assertEqual(list(tabela["atributo"]), base.ATRIBUTOS)
                self.assertTrue((tabela["coef_abs"] >= 0).all())
                soma = np.abs(modelo.named_steps["modelo"].coef_).sum()
                self.assertAlmostEqual(tabela["coef_abs"].sum(), soma)

    def test_sinal_so_quando_ha_uma_coluna(self):
        tabela = itp.coeficientes_por_atributo(self.ajusta("onehot"), self.X.columns)
        tabela = tabela.set_index("atributo")
        self.assertTrue(np.isnan(tabela.loc["genero", "coef"]))
        self.assertGreater(tabela.loc["genero", "colunas"], 1)
        self.assertFalse(np.isnan(tabela.loc["ano", "coef"]))

    def test_le_o_arquivo_oficial_um_coeficiente_por_atributo_e_fold(self):
        colunas = (["nom__%s" % a for a in base.NOMINAIS]
                   + ["ord__%s" % a for a in base.ORDINAIS]
                   + ["remainder__%s" % a for a in base.NUMERICAS])
        bruto = pd.DataFrame([{"modelo": "logistica", "fold": f, "atributo": c,
                               "coeficiente": -0.5 if c.endswith("__ano") else 0.1}
                              for f in range(3) for c in colunas])
        caminho = Path(tempfile.mkdtemp()) / "coeficientes_logistica.csv"
        bruto.to_csv(caminho, index=False)
        coef = itp.coeficientes_oficiais(caminho)
        self.assertEqual(len(coef), 3 * len(base.ATRIBUTOS))
        ano = coef[coef["atributo"] == "ano"]
        self.assertTrue(np.allclose(ano["coef"], -0.5))
        self.assertTrue(np.allclose(ano["coef_abs"], 0.5))

    def test_comparacao_acha_concordancia_perfeita(self):
        atributos = ["a", "b", "c", "d", "e", "f"]
        coef = pd.DataFrame({"atributo": atributos, "coef_abs": [6, 5, 4, 3, 2, 1]})
        imp = pd.DataFrame({"modelo": "m", "atributo": atributos,
                            "media": [.6, .5, .4, .3, .2, .1]})
        linha = itp.comparar(imp, coef).iloc[0]
        self.assertAlmostEqual(linha["spearman"], 1.0)
        self.assertEqual(linha["em_comum_entre_os_5_primeiros"], 5)


class TextoDaArvore(unittest.TestCase):

    def test_no_em_portugues_com_virgula_decimal(self):
        texto = "distribuidora <= 0.44\nsamples = 100.0%\nvalue = [0.75, 0.25]\nclass = fracasso"
        self.assertEqual(itp.traduzir_no(texto),
                         "distribuidora <= 0,44\nfilmes = 100,0%\n"
                         "proporção = [0,75; 0,25]\nclasse = fracasso")

    def test_ramo_cortado_fica_como_esta(self):
        self.assertEqual(itp.traduzir_no("\n  (...)  \n"), "\n  (...)  \n")


class ResumoDaPermutacao(unittest.TestCase):

    def test_posto_um_e_a_maior_queda(self):
        por_fold = pd.DataFrame({
            "modelo": "m", "fold": [0, 0, 1, 1],
            "atributo": ["ano", "genero", "ano", "genero"],
            "importancia": [0.01, 0.05, 0.03, 0.07]})
        r = itp.resumir(por_fold).set_index("atributo")
        self.assertEqual(r.loc["genero", "posto"], 1)
        self.assertAlmostEqual(r.loc["ano", "media"], 0.02)

    def test_figuras_da_importancia_e_da_logistica_sao_gravadas(self):
        rng = np.random.default_rng(0)
        por_fold = pd.DataFrame([
            {"modelo": m, "fold": f, "atributo": a, "importancia": rng.normal(.01, .01)}
            for m in ("arvore", "logistica") for f in range(3) for a in base.ATRIBUTOS])
        coef = pd.DataFrame([{"fold": f, "atributo": a, "coef_abs": rng.uniform()}
                             for f in range(3) for a in base.ATRIBUTOS])
        destino = Path(tempfile.mkdtemp())
        importancia = itp.resumir(por_fold)
        caminhos = [itp.figura_importancia(importancia, destino),
                    itp.figura_logistica(importancia, coef, destino)]
        self.assertTrue(all(c.exists() and c.name.startswith("fig-lf-") for c in caminhos))


def roc_sintetica(semente=42, folds=5, n=200):
    """Curvas e matrizes de dois modelos, um bom e um ao acaso."""
    rng = np.random.default_rng(semente)
    roc, matrizes, aucs = [], [], []
    for modelo, sinal in (("bom", 2.0), ("acaso", 0.0)):
        for f in range(folds):
            y = rng.integers(0, 2, n)
            score = sinal * y + rng.normal(size=n)
            fpr, tpr, _ = roc_curve(y, score)
            roc += [{"modelo": modelo, "fold": f, "fpr": a, "tpr": b}
                    for a, b in zip(fpr, tpr)]
            aucs.append(roc_auc_score(y, score))
            pred = score > sinal / 2
            matrizes.append({"modelo": modelo, "fold": f,
                             "vn": int(((y == 0) & ~pred).sum()),
                             "fp": int(((y == 0) & pred).sum()),
                             "fn": int(((y == 1) & ~pred).sum()),
                             "vp": int(((y == 1) & pred).sum())})
    return pd.DataFrame(roc), pd.DataFrame(matrizes), aucs


class FigurasDaRocEDaMatriz(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.roc, cls.matrizes, cls.aucs = roc_sintetica()

    def test_auc_do_fold_bate_com_o_sklearn(self):
        _, aucs = ff.roc_media(self.roc)
        self.assertTrue(np.allclose(aucs.sort_values(["modelo", "fold"],
                                                     ascending=[False, True])["auc"],
                                    self.aucs))

    def test_curva_media_vai_de_zero_a_um_e_nao_desce(self):
        media, _ = ff.roc_media(self.roc)
        for _, sub in media.groupby("modelo"):
            self.assertEqual(sub["tpr_media"].iloc[0], 0.0)
            self.assertAlmostEqual(sub["tpr_media"].iloc[-1], 1.0)
            self.assertTrue((np.diff(sub["tpr_media"]) >= -1e-12).all())

    def test_matriz_media_e_proporcoes(self):
        m = ff.matriz_media(self.matrizes).set_index("modelo")
        self.assertTrue(np.allclose(m["filmes_por_fold"], 200))
        self.assertTrue((m["filmes_no_total"] == 1000).all())
        self.assertGreater(m.loc["bom", "revocacao"], m.loc["acaso", "revocacao"])

    def test_matriz_recusa_modelo_com_fold_faltando(self):
        incompleta = self.matrizes[~((self.matrizes["modelo"] == "bom")
                                     & (self.matrizes["fold"] == 0))]
        with self.assertRaises(ValueError):
            ff.matriz_media(incompleta)

    def test_figuras_sao_gravadas(self):
        media, aucs = ff.roc_media(self.roc)
        destino = Path(tempfile.mkdtemp())
        caminhos = ff.figuras(media, aucs, ff.matriz_media(self.matrizes), destino)
        self.assertEqual([c.name for c in caminhos],
                         ["fig-lf-roc.png", "fig-lf-roc-folds.png", "fig-lf-matrizes.png"])
        self.assertTrue(all(c.stat().st_size > 0 for c in caminhos))

    def test_coluna_faltando_e_erro_claro(self):
        pasta = Path(tempfile.mkdtemp())
        self.roc.drop(columns="tpr").to_csv(pasta / "roc_por_fold.csv", index=False)
        with self.assertRaises(ValueError):
            ff.ler(pasta / "roc_por_fold.csv", ff.COLUNAS_ROC)


if __name__ == "__main__":
    unittest.main()
