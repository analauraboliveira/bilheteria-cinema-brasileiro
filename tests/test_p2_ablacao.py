# -*- coding: utf-8 -*-
"""Testes da ablacao: a montagem do cubo e a leitura do resultado.

Nenhum destes ajusta modelo. O que pode dar errado aqui nao e o numero, e sim a
contabilidade em volta dele: celula que nao corresponde aos seus niveis, efeito
principal medido contra um recorte desequilibrado, ganho contra a referencia do
modelo errado, modelo sem hiperparametro entrando na tabela como se tivesse sido
medido. Esses erros nao fazem nada falhar, e produzem uma tabela que parece certa.

A interacao tem teste proprio, com uma plantada de propósito. E a razao de o
desenho ser fatorial em vez de uma etapa por vez, entao se a conta nao a
encontrar, o desenho nao esta pagando o que custa.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from final import ablacao  # noqa: E402
from final.modelos import knn, mlp, naive_bayes  # noqa: E402

METRICAS = ablacao.METRICAS


def cubo(modelo, valor, reajusta=False):
    """As 16 celulas de um modelo, com a AUC dada por uma funcao dos niveis."""
    linhas = []
    for c in ablacao.celulas(knn):
        n = c["niveis"]
        auc = valor(n)
        linha = {"modelo": modelo, "rotulo": c["rotulo"], "ligados": c["ligados"],
                 "eh_referencia": c["eh_referencia"], "reajusta": reajusta, **n}
        for m in METRICAS:
            linha["%s_media" % m] = auc
            linha["%s_dp" % m] = 0.01
        linhas.append(linha)
    return pd.DataFrame(linhas)


class Cubo(unittest.TestCase):

    def test_sao_dezesseis_celulas(self):
        for m in (knn, mlp):
            self.assertEqual(len(ablacao.celulas(m)), 16, m.__name__)

    def test_ha_uma_so_referencia_e_ela_tem_tudo_desligado(self):
        refs = [c for c in ablacao.celulas(knn) if c["eh_referencia"]]
        self.assertEqual(len(refs), 1)
        self.assertEqual(refs[0]["rotulo"], "referencia")
        self.assertFalse(any(refs[0]["niveis"].values()))

    def test_nenhuma_celula_se_repete(self):
        rotulos = [c["rotulo"] for c in ablacao.celulas(knn)]
        self.assertEqual(len(rotulos), len(set(rotulos)))

    def test_cada_fator_fica_ligado_em_oito_celulas(self):
        """Desequilibrio aqui estragaria todo efeito principal."""
        celulas = ablacao.celulas(knn)
        for fator in ablacao.FATORES:
            ligadas = [c for c in celulas if c["niveis"][fator]]
            self.assertEqual(len(ligadas), 8, fator)

    def test_a_config_corresponde_aos_niveis(self):
        for c in ablacao.celulas(knn):
            for fator, (etapa, com, sem) in ablacao.FATORES.items():
                esperado = com if c["niveis"][fator] else sem
                self.assertEqual(c["config"][etapa], esperado, (c["rotulo"], fator))

    def test_a_imputacao_vem_do_modulo_e_nao_e_fator(self):
        """Imputar e condicao para o resto rodar, nao escolha de modelagem."""
        self.assertNotIn("ausentes", [e for e, _, _ in ablacao.FATORES.values()])
        for c in ablacao.celulas(knn):
            self.assertEqual(c["config"]["ausentes"],
                             knn.PRE_PROCESSAMENTO["ausentes"])

    def test_a_referencia_e_o_baseline_da_entrega_2(self):
        ref = [c for c in ablacao.celulas(knn) if c["eh_referencia"]][0]
        self.assertEqual(ref["config"]["encoding"], "onehot")
        self.assertEqual(ref["config"]["normalizacao"], "sem")
        self.assertEqual(ref["config"]["reducao"], "sem")
        self.assertEqual(ref["config"]["balanceamento"], "sem")

    def test_a_selecao_entra_como_pca(self):
        """E no PCA que mora a interacao que a Entrega 2 mediu."""
        self.assertEqual(ablacao.FATORES["selecao"][1], "pca")

    def test_montar_aplica_a_config_e_os_parametros(self):
        celula = ablacao.celulas(knn)[0]
        p = ablacao.montar(knn, celula["config"], {"modelo__n_neighbors": 11})
        self.assertEqual(p.named_steps["modelo"].n_neighbors, 11)


class Reajuste(unittest.TestCase):

    def test_os_meus_dois_reajustam(self):
        """Sem reajuste o numero do relatorio sai inflado; com ele, sai teto."""
        for m in (knn, mlp):
            self.assertTrue(hasattr(m, "GRADE_ABLACAO"), m.__name__)

    def test_a_grade_de_ablacao_e_aceita_pelo_pipeline(self):
        for m in (knn, mlp):
            p = m.pipeline()
            for chave, valores in m.GRADE_ABLACAO.items():
                with self.subTest(modulo=m.__name__, chave=chave):
                    p.set_params(**{chave: valores[0]})

    def test_a_grade_de_ablacao_e_menor_que_a_da_busca(self):
        for m in (knn, mlp):
            self.assertLess(len(m.GRADE_ABLACAO), len(m.GRADE), m.__name__)

    def test_a_suavizacao_do_nb_alcanca_o_lado_padronizado(self):
        """Faixa curta demais satura no topo e vira efeito de escala falso.

        A suavizacao do naive bayes multiplica a MAIOR variancia entre as
        colunas, entao ela nao e livre de escala. A busca oficial nunca
        padroniza e se resolve abaixo de 1e-6; a ablacao padroniza em metade
        das celulas, e ali toda variancia vale 1 e o otimo sobe varias ordens
        de grandeza. Medido nos dez folds, a faixa oficial dava -0,1034 de
        efeito de escala com o PCA desligado, onde a deducao preve zero, e a
        faixa larga da -0,0055. Ver reports/final/analise/ablacao_nb_contraste_de_grade.csv.
        """
        faixa = naive_bayes.GRADE_ABLACAO["modelo__var_smoothing"]
        self.assertGreaterEqual(max(faixa), 1.0)
        self.assertGreater(max(faixa), max(naive_bayes.SUAVIZACOES))
        self.assertEqual(naive_bayes.GRADE["modelo__var_smoothing"],
                         naive_bayes.SUAVIZACOES)


class Ganho(unittest.TestCase):

    def test_e_contra_a_referencia_do_mesmo_modelo(self):
        a = cubo("a", lambda n: 0.70 + 0.05 * n["escala"])
        b = cubo("b", lambda n: 0.80 + 0.05 * n["escala"])
        r = ablacao.com_ganho(pd.concat([a, b], ignore_index=True))
        for modelo in ("a", "b"):
            sub = r[r["modelo"] == modelo]
            self.assertAlmostEqual(
                float(sub[sub["eh_referencia"]]["ganho_roc_auc"].iloc[0]), 0.0)
            self.assertAlmostEqual(float(sub["ganho_roc_auc"].max()), 0.05)


class EfeitoPrincipal(unittest.TestCase):

    def test_le_o_efeito_plantado(self):
        r = ablacao.com_ganho(cubo("a", lambda n: 0.70 + 0.05 * n["escala"]))
        e = ablacao.efeitos_principais(r).set_index("fator")
        self.assertAlmostEqual(float(e.loc["escala", "efeito"]), 0.05)
        self.assertAlmostEqual(float(e.loc["encoding", "efeito"]), 0.0)

    def test_cada_lado_tem_oito_celulas(self):
        r = ablacao.com_ganho(cubo("a", lambda n: 0.8))
        self.assertTrue((ablacao.efeitos_principais(r)["celulas"] == 8).all())

    def test_tabela_vazia_nao_quebra(self):
        self.assertTrue(ablacao.efeitos_principais(pd.DataFrame()).empty)


class Interacao(unittest.TestCase):
    """O caso da Entrega 2: o PCA custa 0,065 sem escala e 0,002 com."""

    def _com_interacao(self):
        def valor(n):
            custo = 0.002 if n["escala"] else 0.065
            return 0.70 + 0.05 * n["escala"] - custo * n["selecao"]
        return ablacao.com_ganho(cubo("knn", valor))

    def test_encontra_a_interacao_plantada(self):
        t = ablacao.interacoes(self._com_interacao())
        linha = t[(t["fator"] == "selecao") & (t["condicionado_a"] == "escala")].iloc[0]
        self.assertAlmostEqual(float(linha["efeito_sem"]), -0.065)
        self.assertAlmostEqual(float(linha["efeito_com"]), -0.002)
        self.assertAlmostEqual(float(linha["interacao"]), 0.063)
        self.assertTrue(bool(linha["forte"]))

    def test_nao_inventa_interacao_quando_os_efeitos_sao_aditivos(self):
        aditivo = ablacao.com_ganho(cubo(
            "a", lambda n: 0.70 + 0.05 * n["escala"] - 0.03 * n["selecao"]))
        t = ablacao.interacoes(aditivo)
        self.assertAlmostEqual(float(t["interacao"].abs().max()), 0.0)
        self.assertFalse(t["forte"].any())

    def test_todo_par_aparece_nos_dois_sentidos(self):
        t = ablacao.interacoes(self._com_interacao())
        self.assertEqual(len(t), 12)

    def test_a_interacao_e_a_mesma_nos_dois_sentidos(self):
        """Conferencia da conta: o valor nao pode depender de quem condiciona."""
        t = ablacao.interacoes(self._com_interacao())
        ida = t[(t["fator"] == "selecao") & (t["condicionado_a"] == "escala")]
        volta = t[(t["fator"] == "escala") & (t["condicionado_a"] == "selecao")]
        self.assertAlmostEqual(float(ida.iloc[0]["interacao"]),
                               float(volta.iloc[0]["interacao"]))


class Sensibilidade(unittest.TestCase):

    def test_mede_a_amplitude_do_cubo_inteiro(self):
        r = ablacao.com_ganho(cubo(
            "a", lambda n: 0.70 + 0.05 * n["escala"] - 0.03 * n["selecao"]))
        s = ablacao.sensibilidade(r).iloc[0]
        self.assertAlmostEqual(float(s["amplitude"]), 0.08)
        self.assertAlmostEqual(float(s["melhor"]), 0.05)
        self.assertAlmostEqual(float(s["pior"]), -0.03)

    def test_ordena_do_mais_sensivel_para_o_menos(self):
        sensivel = cubo("sensivel", lambda n: 0.70 + 0.10 * n["escala"])
        surdo = cubo("surdo", lambda n: 0.80)
        r = ablacao.com_ganho(pd.concat([sensivel, surdo], ignore_index=True))
        self.assertEqual(list(ablacao.sensibilidade(r)["modelo"]),
                         ["sensivel", "surdo"])

    def test_nomeia_a_melhor_celula(self):
        r = ablacao.com_ganho(cubo("a", lambda n: 0.70 + 0.05 * n["escala"]))
        self.assertIn("escala", ablacao.sensibilidade(r).iloc[0]["melhor_celula"])


class ModeloSemHiperparametro(unittest.TestCase):

    def test_entra_em_pulados_e_nao_na_tabela(self):
        """Execucao parcial nunca pode ser lida como efeito nulo."""
        with tempfile.TemporaryDirectory() as pasta:
            destino = Path(pasta)
            vazio = destino / "melhores.json"
            vazio.write_text(json.dumps({}), encoding="utf-8")
            res, pulados = ablacao.rodar(["knn"], destino=destino, melhores=vazio)
        self.assertTrue(res.empty)
        self.assertEqual(list(pulados["modelo"]), ["knn"])
        self.assertIn("melhores.json", pulados.iloc[0]["motivo"])

    def test_modulo_inexistente_tambem_e_pulado(self):
        with tempfile.TemporaryDirectory() as pasta:
            destino = Path(pasta)
            arquivo = destino / "melhores.json"
            arquivo.write_text(json.dumps({"inventado": {}}), encoding="utf-8")
            _, pulados = ablacao.rodar(["inventado"], destino=destino,
                                       melhores=arquivo)
        self.assertEqual(pulados.iloc[0]["motivo"], "modulo ausente")


class Descoberta(unittest.TestCase):

    def test_acha_os_modulos_sem_lista_fixa(self):
        achados = ablacao.modulos()
        self.assertIn("knn", achados)
        self.assertIn("mlp", achados)


if __name__ == "__main__":
    unittest.main()
