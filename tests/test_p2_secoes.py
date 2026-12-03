# -*- coding: utf-8 -*-
"""Testes das minhas secoes do relatorio: a forma, nao o conteudo.

A secao vai para o relatorio final com numero que ainda nao existe. O risco e
entregar com lacuna nao preenchida, ou com lacuna que aponta para arquivo que a
execucao nunca vai gravar. Nenhum dos dois quebra nada na hora.

A convencao e uma so:

    «falta: o que falta ← arquivo que preenche»

e enquanto houver uma lacuna, a secao carrega a linha de estado. Quando a
ultima lacuna cair, a linha de estado tem que cair junto, e e esse par que o
teste guarda. O gate da entrega e test_o_relatorio_inteiro_fecha, que varre as
onze secoes e fica vermelho enquanto sobrar buraco em qualquer uma delas.
"""

import re
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
SECOES = RAIZ / "docs" / "final" / "secoes"

LACUNA = re.compile(r"«falta:\s*(?P<o_que>[^←»]+?)\s*(?:←\s*(?P<fonte>[^»]+?))?\s*»")
TOKENS = re.compile(r"(?P<cod>`[^`]+`)|(?P<lac>«falta:[^»]*»)")
ESTADO = "**Estado: esqueleto.**"
DONA = "> Dona: Ana Raquel"

MINHAS = ["conceitos-knn-mlp-preprocessamento.md", "4-1-desempenho.md",
          "4-3-efeito-do-preprocessamento.md", "4-4-analise-dos-resultados.md"]


def texto(nome):
    return (SECOES / nome).read_text(encoding="utf-8")


def lacunas(nome):
    """As lacunas de verdade, sem o exemplo que a ficha da secao cita.

    A ficha cita «falta: ... ← arquivo» entre crases para explicar a convencao.
    Contar esse exemplo faria o gate da entrega nunca ficar verde: com todo
    buraco preenchido, a secao ainda teria uma lacuna, que e a que explica o que
    e uma lacuna.

    Nao da para simplesmente apagar o que esta entre crases antes de contar: a
    lacuna de verdade tem crase dentro dela, no nome do arquivo que a preenche,
    e apaga-la deixaria toda lacuna sem fonte. A precedencia e a mesma do
    conversor: quem abre primeiro ganha, e uma crase aberta antes do « engole a
    lacuna inteira.
    """
    fora = []
    for m in TOKENS.finditer(texto(nome)):
        if m.group("lac"):
            fora.append(LACUNA.match(m.group("lac")))
    return fora


class Existencia(unittest.TestCase):

    def test_as_quatro_secoes_existem(self):
        for nome in MINHAS:
            self.assertTrue((SECOES / nome).exists(), nome)

    def test_cada_uma_declara_a_dona(self):
        """Convencao da E2: quem nao assina vira secao orfa na hora de revisar."""
        for nome in MINHAS:
            self.assertIn(DONA, texto(nome), nome)

    def test_cada_uma_tem_titulo(self):
        for nome in MINHAS:
            self.assertTrue(texto(nome).lstrip().startswith("# "), nome)


class Lacunas(unittest.TestCase):

    def test_toda_lacuna_diz_o_que_falta_e_de_onde_vem(self):
        """Lacuna sem fonte nao da para preencher sem adivinhar."""
        for nome in MINHAS:
            for achado in lacunas(nome):
                with self.subTest(secao=nome, lacuna=achado.group("o_que")):
                    self.assertTrue(achado.group("o_que").strip())
                    self.assertTrue((achado.group("fonte") or "").strip(),
                                    "lacuna sem fonte: %s" % achado.group(0))

    def test_nao_ha_lacuna_malformada(self):
        """Um « sem o » fecha a lacuna no olho e some do regex."""
        for nome in MINHAS:
            t = texto(nome)
            self.assertEqual(t.count("«"), t.count("»"), nome)
            self.assertEqual(t.count("«"), len(LACUNA.findall(t)), nome)

    def test_o_exemplo_da_convencao_nao_conta_como_lacuna(self):
        """Senao o gate da entrega nunca fica verde.

        A ficha de cada secao da 4 cita «falta: ... ← arquivo» entre crases para
        explicar a convencao. Esse exemplo nao e buraco, e quem conta lacuna tem
        que descontar a crase antes de contar.
        """
        for nome in MINHAS:
            if ESTADO not in texto(nome):
                continue
            with self.subTest(secao=nome):
                self.assertGreater(len(LACUNA.findall(texto(nome))),
                                   len(lacunas(nome)),
                                   "a ficha deveria citar o exemplo entre crases")

    def test_a_linha_de_estado_acompanha_as_lacunas(self):
        """Secao com buraco avisa; secao sem buraco nao pode continuar avisando."""
        for nome in MINHAS:
            tem_lacuna = bool(lacunas(nome))
            self.assertEqual(tem_lacuna, ESTADO in texto(nome),
                             "%s: lacunas=%s, marca de esqueleto=%s"
                             % (nome, tem_lacuna, ESTADO in texto(nome)))

    def test_conceitos_nao_depende_de_execucao(self):
        """A unica das quatro que da para fechar antes do Marco 2."""
        self.assertEqual(lacunas("conceitos-knn-mlp-preprocessamento.md"), [])


class Coesao(unittest.TestCase):

    def test_a_4_4_nao_se_sustenta_sozinha(self):
        """Regra do plano: se a 4.4 puder ser lida sem a 4.3, nao esta amarrada."""
        t = texto("4-4-analise-dos-resultados.md")
        self.assertTrue("§4.3" in t or "4.3" in t)
        self.assertTrue("§4.1" in t or "4.1" in t)

    def test_a_regra_de_empate_nao_e_reescrita(self):
        """Ela mora em e2.analise; a secao cita, nao redefine."""
        self.assertIn("e2/analise.py", texto("4-1-desempenho.md"))

    def test_as_ressalvas_conhecidas_estao_escritas(self):
        """Tres limites ja medidos que nao podem sumir na revisao de texto.

        A marca do hiperparametro congelado era "limite inferior" e passou a ser
        "limite superior" quando a ablacao rodou: o modelo congelado nao se
        adapta a celula hostil, entao a distancia medida entre celulas e maior
        que o fator sozinho, e a redacao correta e "vale ate X".
        """
        quatro_quatro = texto("4-4-analise-dos-resultados.md")
        for marca in ("0,087", "90%", "limite superior"):
            self.assertIn(marca, quatro_quatro, marca)


def todas_as_secoes():
    """Toda secao do relatorio, nao so as minhas, em ordem estavel."""
    return sorted(p.name for p in SECOES.glob("*.md"))


def pendentes(nomes):
    aberto = {n: [a.group("o_que") for a in lacunas(n)] for n in nomes}
    return {n: v for n, v in aberto.items() if v}


def relato(abertas):
    """A mensagem de falha nomeia secao e buraco, para nao obrigar a procurar."""
    total = sum(len(v) for v in abertas.values())
    linhas = ["%d lacunas abertas no relatorio:" % total]
    for nome in sorted(abertas):
        for o_que in abertas[nome]:
            linhas.append("  %s -> %s" % (nome, o_que))
    return chr(10).join(linhas)


class Entrega(unittest.TestCase):

    def test_nenhuma_lacuna_sobrou(self):
        """O gate das minhas quatro secoes.

        Antes daqui saia um SkipTest enquanto houvesse buraco, e teste pulado e
        verde: o gate nunca conseguia ficar vermelho, que era exatamente o que a
        docstring dele prometia. A promessa agora e cumprida com falha de teste.
        """
        abertas = pendentes(MINHAS)
        self.assertEqual(abertas, {}, relato(abertas) if abertas else "")

    def test_o_relatorio_inteiro_fecha(self):
        """O gate da entrega, sobre as onze secoes, nao so sobre as minhas.

        A secao 5 nao era coberta por teste nenhum, e foi onde a ultima lacuna
        sobrou. Um gate que olha so as proprias secoes nao responde a pergunta
        que importa na vespera, que e se o relatorio inteiro tem buraco.
        """
        abertas = pendentes(todas_as_secoes())
        self.assertEqual(abertas, {}, relato(abertas) if abertas else "")


if __name__ == "__main__":
    unittest.main()
