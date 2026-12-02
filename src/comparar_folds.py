# -*- coding: utf-8 -*-
"""Quais conclusoes da Entrega 2 sobrevivem ao protocolo de 10 folds.

O enunciado do projeto final exige validacao cruzada de 10 folds; a Entrega 2
usou 5. Trocar o numero troca a particao inteira, entao nenhuma conclusao da E2
vale por heranca: cada uma tem que ser remedida.

AS TRES RODADAS, E POR QUE SAO TRES
  oficial    reports/e2/                 5 folds, Linux, Python 3.13, sklearn 1.9.1
  controle   reports/e2_controle_5fold/  5 folds, a maquina onde o final roda
  final      reports/e2_10fold/         10 folds, a mesma maquina

Sem o controle, uma conclusao que mudasse entre a oficial e a de 10 folds teria
duas explicacoes possiveis, o numero de folds e o ambiente, e nenhuma maneira de
separa-las. Com ele a leitura fica direta:

  oficial == controle  e  controle != final   -> quem mudou foi o protocolo
  oficial != controle                         -> o ambiente tambem mexe, e isso
                                                 e resultado que vai escrito

Executar:
  python src/comparar_folds.py
Saida:
  reports/e2_10fold/comparacao_folds.csv   uma linha por etapa e opcao
  reports/e2_10fold/comparacao_resumo.csv  amplitude e empates com o baseline
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2 import analise  # noqa: E402
from e2.espaco import ETAPAS  # noqa: E402
from e2.metricas import PRINCIPAL  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
RODADAS = {
    "oficial": RAIZ / "reports" / "e2",
    "controle": RAIZ / "reports" / "e2_controle_5fold",
    "final": RAIZ / "reports" / "e2_10fold",
}
SAIDA = RAIZ / "reports" / "e2_10fold"

# o balanceamento nao move a AUC por construcao: ela mede ordenacao, e reamostrar
# nao reordena. O efeito dele aparece na decisao, entao ele e lido em revocacao e
# precisao tambem, senao a conclusao da E2 sobre ele fica sem como ser conferida
METRICAS = [PRINCIPAL, "f1", "recall", "precision"]


def carregar():
    """As rodadas que existem em disco, com aviso de qual falta."""
    presentes = {}
    for nome, pasta in RODADAS.items():
        caminho = pasta / "resultados.csv"
        if not caminho.exists():
            print("ausente, sera pulada: %s" % caminho.relative_to(RAIZ).as_posix())
            continue
        r = pd.read_csv(caminho)
        if len(r) != 144:
            print("atencao: %s tem %d linhas, nao 144" % (nome, len(r)))
        presentes[nome] = r
    if "final" not in presentes:
        raise SystemExit("a rodada de 10 folds e obrigatoria; rode "
                         "python src/executar_e2.py --folds 10")
    return presentes


def efeitos(rodadas):
    """Vitorias, empates, derrotas e ganho de cada opcao, nas tres rodadas.

    Reaproveita analise.efeito_por_etapa, que e a mesma funcao que gerou os
    numeros do relatorio da E2 - a comparacao so vale se o criterio for o mesmo.
    """
    blocos = []
    for metrica in METRICAS:
        for nome, res in rodadas.items():
            for etapa in ETAPAS:
                t = analise.efeito_por_etapa(res, etapa, metrica)
                t.insert(0, "rodada", nome)
                t.insert(0, "metrica", metrica)
                blocos.append(t)
    tabela = pd.concat(blocos, ignore_index=True)
    # a opcao de referencia nao se compara consigo mesma; fica so a media dela
    tabela["placar"] = tabela.apply(
        lambda l: "referencia" if l["referencia"]
        else "%dV %dE %dD" % (l["vitorias"], l["empates"], l["derrotas"]), axis=1)
    return tabela


def lado_a_lado(tabela, metrica=PRINCIPAL):
    """A tabela que vai para o relatorio: uma linha por opcao, uma coluna por rodada."""
    t = tabela[tabela["metrica"] == metrica]
    largo = t.pivot_table(index=["etapa", "opcao"], columns="rodada",
                          values=["media", "ganho_medio"], aggfunc="first")
    placar = t.pivot_table(index=["etapa", "opcao"], columns="rodada",
                           values="placar", aggfunc="first")
    placar.columns = pd.MultiIndex.from_product([["placar"], placar.columns])
    return pd.concat([largo, placar], axis=1).round(4)


# um veredito que troca de valor pode ter duas causas muito diferentes, e o
# relatorio precisa saber qual: ou o efeito da tecnica mudou, ou so a regua
# mudou de tamanho. A regra de empate do enunciado compara a diferenca com o
# desvio entre folds, e esse desvio depende do tamanho do fold de teste: com 10
# folds cada teste tem 259 filmes em vez de 518, a estimativa de cada fold fica
# mais ruidosa e o desvio sobe. Entao a regua afrouxa quando o numero de folds
# sobe, e sozinha ela faria qualquer efeito pequeno virar empate.
# O ganho medio pareado nao depende disso. Comparar os dois separa as causas
LIMIAR_GANHO = 0.005


def veredito(tabela, metrica=PRINCIPAL):
    """Para cada opcao, se a conclusao da E2 se mantem em 10 folds.

    Duas leituras, de proposito. A primeira e o sinal do placar pareado, que e o
    que o relatorio da E2 afirma. A segunda e o ganho medio, que mede o efeito
    sem passar pela regra de empate. Quando a primeira muda e a segunda nao, o
    que mudou foi a regua, nao a tecnica, e isso e o que a §4.3 tem que dizer.
    """
    t = tabela[(tabela["metrica"] == metrica) & (~tabela["referencia"])]

    def sinal(linha):
        if linha["vitorias"] > 0 and linha["derrotas"] == 0:
            return "vence"
        if linha["derrotas"] > 0 and linha["vitorias"] == 0:
            return "perde"
        return "empata"

    t = t.assign(sinal=t.apply(sinal, axis=1))
    largo = t.pivot_table(index=["etapa", "opcao"], columns="rodada",
                          values="sinal", aggfunc="first")
    ganho = t.pivot_table(index=["etapa", "opcao"], columns="rodada",
                          values="ganho_medio", aggfunc="first")
    for coluna in ("oficial", "controle", "final"):
        if coluna not in largo.columns:
            largo[coluna] = pd.NA
        if coluna not in ganho.columns:
            ganho[coluna] = float("nan")
    largo = largo.join(ganho.add_prefix("ganho_"))
    largo["ganho_mudou"] = (largo["ganho_final"] - largo["ganho_oficial"]).abs() > LIMIAR_GANHO

    def ler(linha):
        o, c, f = linha["oficial"], linha["controle"], linha["final"]
        base_cinco = o if pd.isna(c) else c
        aviso = "" if not pd.isna(c) or o == f else "; ambiente nao controlado"
        if not pd.isna(c) and o != c:
            return "AMBIENTE tambem mexe: %s -> %s" % (o, c)
        if base_cinco == f:
            return "mantem"
        if linha["ganho_mudou"]:
            return "MUDA de verdade: %s -> %s, e o ganho mudou%s" % (base_cinco, f, aviso)
        return "so a regua afrouxou: %s -> %s, ganho igual%s" % (base_cinco, f, aviso)

    largo["leitura"] = largo.apply(ler, axis=1)
    return largo.reset_index()


def resumo(rodadas, metrica=PRINCIPAL):
    """Amplitude da grade e quantas combinacoes empatam com o baseline."""
    linhas = []
    for nome, res in rodadas.items():
        r = analise.ranking(res, metrica)
        linhas.append({
            "rodada": nome,
            "combinacoes_validas": len(r),
            "pior": r[metrica + "_media"].min(),
            "melhor": r[metrica + "_media"].max(),
            "amplitude": r[metrica + "_media"].max() - r[metrica + "_media"].min(),
            "desvio_tipico_entre_folds": r[metrica + "_dp"].median(),
            "empatam_com_a_melhor": int(r["empata_com_a_melhor"].sum()),
            "empatam_com_o_baseline": int(r["empata_com_o_baseline"].sum()),
            "posicao_do_baseline": int(
                r.loc[r["empata_com_o_baseline"].idxmax(), "posicao"]
                if "posicao" in r else -1),
        })
    return pd.DataFrame(linhas).round(4)


def main():
    rodadas = carregar()
    SAIDA.mkdir(parents=True, exist_ok=True)

    tabela = efeitos(rodadas)
    tabela.to_csv(SAIDA / "comparacao_folds.csv", index=False, encoding="utf-8")

    v = veredito(tabela)
    v.to_csv(SAIDA / "comparacao_veredito.csv", index=False, encoding="utf-8")

    r = resumo(rodadas)
    r.to_csv(SAIDA / "comparacao_resumo.csv", index=False, encoding="utf-8")

    print("\n== AMPLITUDE DA GRADE, por rodada ==")
    print(r.to_string(index=False))

    print("\n== EFEITO DE CADA OPCAO em %s, lado a lado ==" % PRINCIPAL)
    print(lado_a_lado(tabela).to_string())

    print("\n== A CONCLUSAO DA E2 SE MANTEM? ==")
    print(v.to_string(index=False))

    mantem = v["leitura"].eq("mantem").sum()
    regua = v["leitura"].str.startswith("so a regua").sum()
    real = v["leitura"].str.startswith("MUDA de verdade").sum()
    print("\n%d de %d conclusoes se mantem." % (mantem, len(v)))
    print("%d mudaram so porque a regra de empate afrouxou com folds menores."
          % regua)
    print("%d mudaram com o efeito junto; so estas sao mudanca de conclusao."
          % real)
    print("\nDesvio tipico entre folds, que e a regua da regra de empate:")
    print(r[["rodada", "desvio_tipico_entre_folds", "empatam_com_o_baseline"]]
          .to_string(index=False))

    for nome in ("comparacao_folds.csv", "comparacao_veredito.csv",
                 "comparacao_resumo.csv"):
        print("gravado: %s" % (SAIDA / nome).relative_to(RAIZ).as_posix())


if __name__ == "__main__":
    main()
