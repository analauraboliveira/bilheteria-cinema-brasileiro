# -*- coding: utf-8 -*-
"""Testes da leitura final: empate, postos, Friedman e Nemenyi.

Tudo aqui roda sobre tabela sintetica, de proposito. O que precisa estar certo
nao e o numero que sair da execucao oficial, e sim a conta: um posto invertido,
uma diferenca critica com a constante errada ou um empate calculado por uma
segunda implementacao da regra produzem um relatorio que parece certo e afirma o
contrario do que os dados dizem.

A diferenca critica e conferida contra a tabela publicada de Demsar 2006, que e
a unica fonte externa disponivel para esta conta.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import analisar_final as af  # noqa: E402
from e2 import analise  # noqa: E402


def sintetico(medias, dp=0.01, folds=10, semente=42):
    """Uma tabela de folds com media controlada por modelo."""
    rng = np.random.default_rng(semente)
    linhas = []
    for modelo, media in medias.items():
        for f in range(folds):
            linhas.append({"modelo": modelo, "fold": f,
                           "roc_auc": float(media + rng.normal(0, dp))})
    return pd.DataFrame(linhas)


def pareado(medias, dp_fold=0.03, dp_modelo=0.002, folds=10, semente=7):
    """Folds com um efeito comum, que e o que torna a comparacao pareada.

    O sintetico acima sorteia ruido independente por modelo, e nessa condicao a
    diferenca entre dois modelos tem desvio maior que o de cada um. A realidade
    e o contrario: fold dificil e dificil para todos, entao o desvio da
    diferenca e bem menor que o desvio de cada modelo, e e exatamente ai que a
    regra antiga declara empate onde um modelo perde sempre.
    """
    rng = np.random.default_rng(semente)
    efeito = rng.normal(0, dp_fold, folds)
    linhas = []
    for modelo, media in medias.items():
        for f in range(folds):
            linhas.append({"modelo": modelo, "fold": f,
                           "roc_auc": float(media + efeito[f]
                                            + rng.normal(0, dp_modelo))})
    return pd.DataFrame(linhas)


class Tabela(unittest.TestCase):

    def test_ordena_do_melhor_para_o_pior(self):
        t = af.tabela(sintetico({"a": 0.90, "b": 0.70, "c": 0.80}))
        self.assertEqual(list(t["modelo"]), ["a", "c", "b"])
        self.assertEqual(list(t["posicao"]), [1, 2, 3])

    def test_o_empate_e_o_do_posteste_que_a_secao_imprime(self):
        """Uma regra so na pagina: a tabela e o Nemenyi logo abaixo dela."""
        folds = sintetico({"a": 0.90, "b": 0.899, "c": 0.70})
        t = af.tabela(folds)
        p = af.postos(folds)
        cd = af.diferenca_critica(len(p), 10)
        for _, linha in t.iterrows():
            distancia = abs(p[linha["modelo"]] - p.iloc[0])
            self.assertEqual(bool(linha["empata_com_o_melhor"]), distancia <= cd)

    def test_quem_perde_em_todos_os_folds_nao_empata(self):
        """O defeito que a regra da entrega 2 deixava passar nesta base.

        O caso so prova alguma coisa se a regra antiga tivesse declarado empate,
        e a primeira asercao existe para garantir que ele continue sendo esse
        caso se alguem mexer nos numeros.
        """
        folds = pareado({"a": 0.88, "b": 0.87, "c": 0.86})
        r = af.resumo(folds).set_index("modelo")
        self.assertTrue(bool(analise.empata(r.loc["c"], r.loc["a"], "roc_auc")))

        t = af.tabela(folds).set_index("modelo")
        self.assertEqual(int(t.loc["c", "derrotas_para_o_melhor"]), 10)
        self.assertFalse(bool(t.loc["c", "empata_com_o_melhor"]))

    def test_quem_fica_longe_nao_empata(self):
        t = af.tabela(sintetico({"a": 0.90, "b": 0.60}, dp=0.002))
        self.assertTrue(t.iloc[0]["empata_com_o_melhor"])
        self.assertFalse(t.iloc[1]["empata_com_o_melhor"])

    def test_vencedores_traz_todos_os_que_empatam(self):
        folds = sintetico({"a": 0.90, "b": 0.9005, "c": 0.60}, dp=0.02)
        nomes = af.vencedores(folds)
        self.assertIn("a", nomes)
        self.assertIn("b", nomes)
        self.assertNotIn("c", nomes)

    def test_media_e_desvio_saem_dos_mesmos_folds_do_teste(self):
        folds = sintetico({"a": 0.90, "b": 0.70, "c": 0.80})
        r = af.resumo(folds).set_index("modelo")
        bruto = folds[folds["modelo"] == "a"]["roc_auc"]
        self.assertAlmostEqual(r.loc["a", "roc_auc_media"], bruto.mean())
        self.assertAlmostEqual(r.loc["a", "roc_auc_dp"], bruto.std(ddof=1))


class Postos(unittest.TestCase):

    def test_o_melhor_tem_posto_um(self):
        p = af.postos(sintetico({"a": 0.90, "b": 0.70, "c": 0.50}, dp=0.001))
        self.assertAlmostEqual(p["a"], 1.0)
        self.assertAlmostEqual(p["c"], 3.0)

    def test_fold_facil_nao_pesa_mais(self):
        """O posto e por fold, entao um fold onde todos vao bem nao decide nada."""
        linhas = []
        for f in range(10):
            nivel = 0.95 if f == 0 else 0.60
            for modelo, salto in (("a", 0.02), ("b", 0.0)):
                linhas.append({"modelo": modelo, "fold": f,
                               "roc_auc": nivel + salto})
        p = af.postos(pd.DataFrame(linhas))
        self.assertAlmostEqual(p["a"], 1.0)
        self.assertAlmostEqual(p["b"], 2.0)

    def test_a_matriz_usa_a_mesma_ordem_de_fold_para_todos(self):
        tab = af.matriz(sintetico({"a": 0.9, "b": 0.8}))
        self.assertEqual(list(tab.index), list(range(10)))


class Friedman(unittest.TestCase):

    def test_rejeita_quando_os_modelos_diferem(self):
        f = af.friedman(sintetico({"a": 0.90, "b": 0.75, "c": 0.60}, dp=0.005))
        self.assertTrue(f["rejeita"])
        self.assertLess(f["p"], 0.05)

    def test_nao_rejeita_quando_sao_o_mesmo_modelo(self):
        f = af.friedman(sintetico({"a": 0.80, "b": 0.80, "c": 0.80}, dp=0.03))
        self.assertFalse(f["rejeita"])

    def test_exige_tres_modelos(self):
        with self.assertRaises(ValueError):
            af.friedman(sintetico({"a": 0.9, "b": 0.8}))

    def test_conta_modelos_e_folds(self):
        f = af.friedman(sintetico({"a": 0.9, "b": 0.8, "c": 0.7}))
        self.assertEqual((f["modelos"], f["folds"]), (3, 10))


class DiferencaCritica(unittest.TestCase):
    """Conferida contra a tabela de q publicada em Demsar 2006."""

    def test_oito_modelos_dez_folds(self):
        # q_0,05 para k = 8 e 3,031; CD = q * raiz(k(k+1)/6N)
        esperado = 3.031 * np.sqrt(8 * 9 / (6.0 * 10))
        self.assertAlmostEqual(af.diferenca_critica(8, 10), esperado, places=2)

    def test_tres_modelos(self):
        esperado = 2.343 * np.sqrt(3 * 4 / (6.0 * 10))
        self.assertAlmostEqual(af.diferenca_critica(3, 10), esperado, places=2)

    def test_encolhe_com_mais_folds(self):
        """Mais blocos, mais poder: a distancia exigida cai."""
        self.assertLess(af.diferenca_critica(8, 20), af.diferenca_critica(8, 10))

    def test_cresce_com_mais_modelos(self):
        self.assertGreater(af.diferenca_critica(12, 10), af.diferenca_critica(4, 10))


class Nemenyi(unittest.TestCase):

    def test_separa_os_extremos_e_nao_os_vizinhos(self):
        folds = sintetico({"a": 0.90, "b": 0.88, "c": 0.55}, dp=0.004)
        pares, cd = af.nemenyi(folds)
        self.assertGreater(cd, 0)
        ac = pares[(pares["a"] == "a") & (pares["b"] == "c")]
        self.assertTrue(bool(ac.iloc[0]["separa"]))

    def test_todo_par_aparece_uma_vez(self):
        pares, _ = af.nemenyi(sintetico({"a": 0.9, "b": 0.8, "c": 0.7, "d": 0.6}))
        self.assertEqual(len(pares), 6)

    def test_grupos_nao_separam_quem_esta_perto(self):
        blocos, _ = af.grupos_indistintos(
            sintetico({"a": 0.90, "b": 0.899, "c": 0.50}, dp=0.004))
        juntos = [b for b in blocos if "a" in b and "b" in b]
        self.assertTrue(juntos)
        self.assertFalse(any("c" in b and "a" in b for b in blocos))


class Entrada(unittest.TestCase):

    def test_reclama_de_coluna_que_falta(self):
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta)
            pd.DataFrame({"roc_auc": [0.8]}).to_csv(
                caminho / "resultados_folds.csv", index=False)
            with self.assertRaises(ValueError) as erro:
                af.carregar(caminho)
        self.assertIn("modelo", str(erro.exception))


class Figuras(unittest.TestCase):

    def test_grava_as_figuras_com_o_prefixo_combinado(self):
        folds = sintetico({"a": 0.90, "b": 0.82, "c": 0.70, "d": 0.65}, dp=0.01)
        sens = pd.DataFrame([
            {"modelo": "a", "eixo": "escala", "amplitude": 0.08},
            {"modelo": "a", "eixo": "encoding", "amplitude": 0.01},
            {"modelo": "b", "eixo": "escala", "amplitude": 0.00},
            {"modelo": "b", "eixo": "encoding", "amplitude": 0.02},
        ])
        with tempfile.TemporaryDirectory() as pasta:
            caminhos = af.figuras(folds, pasta, sens)
            self.assertGreaterEqual(len(caminhos), 3)
            for c in caminhos:
                self.assertTrue(c.exists())
                self.assertTrue(c.name.startswith(af.PREFIXO), c.name)


if __name__ == "__main__":
    unittest.main()
