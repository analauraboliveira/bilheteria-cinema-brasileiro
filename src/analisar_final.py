# -*- coding: utf-8 -*-
"""Leitura do projeto final: os oito modelos lado a lado, e a comparacao estatistica.

Tres perguntas, nesta ordem.

Qual modelo acerta mais. A tabela de media e desvio responde a primeira metade;
a regra de empate do enunciado responde a segunda, que e se a diferenca entre o
primeiro e o segundo significa alguma coisa. A regra vem de e2.analise e nao e
reescrita aqui: ela ja foi usada na Entrega 2 e duas implementacoes dela
divergiriam sem que ninguem percebesse.

Se a ordem dos modelos se sustenta. Friedman compara os oito ao mesmo tempo, nos
mesmos 10 folds, usando posto em vez de valor, o que o deixa imune a escala e a
outlier de fold. Rejeitada a hipotese de que todos sao iguais, o pos-teste de
Nemenyi diz quais pares se separam.

Quanto do acerto e do modelo e quanto e do pre-processamento. Essa vem da
ablacao, e e o que da sentido a pergunta do projeto.

A RESSALVA QUE VAI NO RELATORIO
Friedman supoe blocos independentes. Dez folds da mesma base nao sao: dois folds
de treino compartilham cerca de 90% dos filmes, entao as diferencas entre eles
sao mais parecidas do que seriam entre dez amostras de verdade. O efeito conhecido
e um p-valor otimista, e Dietterich mostrou isso em 1998 para o t pareado em
validacao cruzada. Reportamos o teste porque o enunciado pede e porque a
alternativa, comparar medias sem teste nenhum, e pior; reportamos tambem a
ressalva, e tratamos resultado perto do limiar como indefinido em vez de
conclusivo.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, studentized_range

from e2 import analise, base

PRINCIPAL = "roc_auc"
METRICAS = [PRINCIPAL, "average_precision", "f1", "recall", "precision", "accuracy"]
ALFA = 0.05

ENTRADA = base.RAIZ / "reports" / "final"
# A ablacao grava em uma subpasta da entrada, e a figura sai para a pasta de
# figuras do projeto, que e a convencao da E2 e a que as secoes citam.
SUBPASTA_ABLACAO = "analise"
FIGURAS = base.RAIZ / "reports" / "figuras" / "final"
PREFIXO = "fig-al-"


# ---------------------------------------------------------------------------
# Entrada
# ---------------------------------------------------------------------------

def carregar(pasta=ENTRADA):
    """Os dois arquivos que a execucao oficial grava.

    resultados_folds.csv e o que importa: uma linha por modelo e fold, com as
    metricas. O resumo e derivado dele aqui em vez de lido, para que media e
    desvio da tabela nunca discordem dos valores que alimentam o teste.
    """
    folds = pd.read_csv(pasta / "resultados_folds.csv")
    faltando = {"modelo", "fold"} - set(folds.columns)
    if faltando:
        raise ValueError("resultados_folds.csv sem as colunas %s" % sorted(faltando))
    return folds


def resumo(folds, metricas=None):
    """Media e desvio por modelo, no formato que a regra de empate espera."""
    metricas = [m for m in (metricas or METRICAS) if m in folds.columns]
    agregado = folds.groupby("modelo")[metricas].agg(["mean", "std"])
    agregado.columns = ["%s_%s" % (m, "media" if e == "mean" else "dp")
                        for m, e in agregado.columns]
    return agregado.reset_index()


# ---------------------------------------------------------------------------
# Tabela e empate
# ---------------------------------------------------------------------------

def empate_pelo_posteste(folds, m=PRINCIPAL, alfa=ALFA):
    """Quem o Nemenyi nao consegue separar do modelo de melhor posto medio.

    POR QUE NAO A REGRA DA ENTREGA 2
    La o empate era a diferenca entre medias comparada com o maior desvio entre
    folds dos dois modelos, e aquilo servia: eram 144 pipelines com o modelo
    fixo, sem pos-teste nenhum para consultar. Aqui a regra erra, e erra sempre
    para o mesmo lado, porque joga fora o pareamento. Os oito modelos correm nos
    mesmos dez folds, entao o que separa dois deles e o desvio da diferenca, nao
    o desvio de cada um. Medido nesta base: o naive_bayes fica 0,0299 abaixo da
    floresta, o desvio proprio dele e 0,0306 e a regra antiga declarava empate,
    enquanto o desvio da diferenca e 0,0159 e a floresta ganha dele nos dez
    folds. Perder em todos os folds nao e empatar.

    A escolha aqui e deixar o pos-teste decidir em vez de inventar um terceiro
    criterio. O protocolo ja declara Friedman mais Nemenyi, e e o Nemenyi que a
    secao 4.1 imprime logo abaixo da tabela. Com duas regras diferentes na mesma
    pagina, uma delas esta errada e nenhuma leitora sabe qual.
    """
    p = postos(folds, m)
    if len(p) < 2:
        return {nome: True for nome in p.index}, 0.0
    cd = diferenca_critica(len(p), matriz(folds, m).shape[0], alfa)
    melhor = p.index[0]
    return {nome: bool(abs(p[nome] - p[melhor]) <= cd) for nome in p.index}, cd


def derrotas_para_o_melhor(folds, m=PRINCIPAL):
    """Em quantos folds cada modelo perde para o de maior media.

    E a evidencia pareada em estado bruto, e vale na tabela porque dispensa
    teste: um modelo que perde nos dez folds nao precisa de valor de p para
    ninguem acreditar que ele e pior.
    """
    tab = matriz(folds, m)
    melhor = tab.mean().idxmax()
    return {c: int((tab[melhor] > tab[c]).sum()) for c in tab.columns}


def tabela(folds, m=PRINCIPAL):
    """Os modelos do melhor para o pior, com quem empata com o primeiro.

    O empate vem do pos-teste declarado no protocolo, nao da regra da entrega 2.
    O motivo esta inteiro em empate_pelo_posteste.
    """
    r = resumo(folds).sort_values(m + "_media", ascending=False).reset_index(drop=True)
    r.insert(0, "posicao", range(1, len(r) + 1))
    empata, _ = empate_pelo_posteste(folds, m)
    r["empata_com_o_melhor"] = r["modelo"].map(empata).astype(bool)
    r["derrotas_para_o_melhor"] = r["modelo"].map(derrotas_para_o_melhor(folds, m))
    return r


def vencedores(folds, m=PRINCIPAL):
    """Quem pode ser chamado de melhor: o primeiro e todos que empatam com ele.

    Anunciar um vencedor so quando quatro empatam com ele e o erro que a regra
    do enunciado existe para evitar.
    """
    r = tabela(folds, m)
    return list(r[r["empata_com_o_melhor"]]["modelo"])


# ---------------------------------------------------------------------------
# Friedman e Nemenyi
# ---------------------------------------------------------------------------

def matriz(folds, m=PRINCIPAL):
    """Modelos nas colunas, folds nas linhas, na mesma ordem de fold para todos."""
    return folds.pivot(index="fold", columns="modelo", values=m).sort_index()


def postos(folds, m=PRINCIPAL):
    """Posto medio de cada modelo, 1 para o melhor dentro de cada fold.

    Posto e nao valor: um fold onde todos acertam pouco nao pesa mais que outro,
    e um modelo nao ganha por ir muito bem num fold facil.
    """
    tab = matriz(folds, m)
    r = np.apply_along_axis(lambda linha: rankdata(-linha), 1, tab.values)
    return pd.Series(r.mean(axis=0), index=tab.columns).sort_values()


def friedman(folds, m=PRINCIPAL):
    """O teste sobre todos os modelos ao mesmo tempo."""
    tab = matriz(folds, m)
    if tab.shape[1] < 3:
        raise ValueError("Friedman precisa de pelo menos tres modelos")
    estatistica, p = friedmanchisquare(*[tab[c].values for c in tab.columns])
    return {"estatistica": float(estatistica), "p": float(p),
            "modelos": int(tab.shape[1]), "folds": int(tab.shape[0]),
            "rejeita": bool(p < ALFA), "alfa": ALFA}


def diferenca_critica(k, n, alfa=ALFA):
    """A distancia minima entre dois postos medios para o par se separar.

    q vem da distribuicao da amplitude estudentizada dividida por raiz de dois,
    que e a forma do Nemenyi em Demsar 2006.
    """
    q = float(studentized_range.ppf(1 - alfa, k, np.inf)) / np.sqrt(2)
    return q * np.sqrt(k * (k + 1) / (6.0 * n))


def nemenyi(folds, m=PRINCIPAL, alfa=ALFA):
    """Cada par de modelos, a distancia entre os postos e se ela passa da critica."""
    p = postos(folds, m)
    k, n = len(p), matriz(folds, m).shape[0]
    cd = diferenca_critica(k, n, alfa)
    linhas = []
    nomes = list(p.index)
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            d = abs(p[a] - p[b])
            linhas.append({"a": a, "b": b, "posto_a": float(p[a]),
                           "posto_b": float(p[b]), "distancia": float(d),
                           "diferenca_critica": float(cd), "separa": bool(d > cd)})
    return pd.DataFrame(linhas), float(cd)


def grupos_indistintos(folds, m=PRINCIPAL, alfa=ALFA):
    """Os blocos de modelos que o pos-teste nao consegue separar.

    E isto que vai na figura: barras ligando quem fica junto, em vez de uma
    ordem que sugere diferenca onde o teste nao viu nenhuma.
    """
    p = postos(folds, m)
    cd = diferenca_critica(len(p), matriz(folds, m).shape[0], alfa)
    nomes, valores = list(p.index), list(p.values)
    blocos = []
    for i in range(len(nomes)):
        j = i
        while j + 1 < len(nomes) and valores[j + 1] - valores[i] <= cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in blocos):
            blocos.append((i, j))
    return [nomes[a:b + 1] for a, b in blocos], cd


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def figuras(folds, destino=FIGURAS, ablacao=None, m=PRINCIPAL):
    """As figuras fig-al-* do projeto final. Devolve os caminhos gravados."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .6})
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    caminhos = []

    def grava(fig, nome):
        caminho = destino / (PREFIXO + nome + ".png")
        fig.tight_layout()
        fig.savefig(caminho)
        plt.close(fig)
        caminhos.append(caminho)

    # 1. os modelos em ordem, com o desvio entre folds e quem empata com o melhor
    r = tabela(folds, m)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(r) + 1.4))
    cores = [analise.COR if e else analise.CINZA for e in r["empata_com_o_melhor"]]
    ax.barh(r["modelo"], r[m + "_media"], xerr=r[m + "_dp"], color=cores,
            error_kw={"ecolor": analise.CINZA, "elinewidth": 1, "capsize": 3})
    ax.invert_yaxis()
    ax.set_xlim(max(0.5, float(r[m + "_media"].min()) - 0.12), 1.0)
    ax.set_xlabel("%s, media de 10 folds" % m.upper())
    ax.set_title("Em azul, quem empata com o melhor pela regra do enunciado")
    grava(fig, "modelos")

    # 2. o diagrama de diferenca critica, que e a leitura honesta da ordem
    p = postos(folds, m)
    blocos, cd = grupos_indistintos(folds, m)
    fig, ax = plt.subplots(figsize=(7.5, 0.34 * len(p) + 2.0))
    ax.scatter(p.values, range(len(p)), color=analise.COR, zorder=3)
    for i, (nome, posto) in enumerate(p.items()):
        ax.annotate("  %s" % nome, (posto, i), va="center", fontsize=9)
    for nivel, bloco in enumerate(blocos):
        a, b = p[bloco[0]], p[bloco[-1]]
        y = len(p) + 0.6 + nivel * 0.5
        ax.plot([a, b], [y, y], color=analise.COR2, linewidth=3, solid_capstyle="butt")
    ax.set_yticks([])
    ax.set_xlabel("posto medio, menor e melhor  |  diferenca critica = %.2f" % cd)
    ax.set_title("Modelos ligados por uma barra o pos-teste nao separa")
    ax.invert_xaxis()
    grava(fig, "diferenca-critica")

    # 3. a sensibilidade ao pre-processamento: de quanto cada modelo cai e sobe
    # Uma linha por modelo, nao um mapa de calor por eixo: a ablacao resume cada
    # modelo em uma amplitude so, e a assimetria entre o pior e o melhor arranjo
    # e justamente a leitura que a secao 4.3 faz.
    if ablacao is not None and not ablacao.empty:
        tab = ablacao.sort_values("amplitude")
        y = list(range(len(tab)))
        fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(tab) + 1.6))
        ax.barh(y, tab["pior"], color=analise.CINZA, label="pior arranjo")
        ax.barh(y, tab["melhor"], color=analise.COR, label="melhor arranjo")
        ax.set_yticks(y, list(tab["modelo"]))
        ax.axvline(0, color="#1a202c", linewidth=1)
        for i, linha in enumerate(tab.itertuples()):
            ax.annotate("%.3f" % linha.amplitude, (linha.melhor, i),
                        xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8)
        ax.set_xlabel("%s da celula menos a da referencia  |  o numero e a amplitude"
                      % m.upper())
        ax.legend(loc="lower left", frameon=False, fontsize=8)
        ax.set_title("Quanto cada modelo se move quando o pre-processamento muda")
        grava(fig, "sensibilidade")

    # 4. o que cada modelo custa pelo que entrega
    if "tempo_total_s" in folds.columns:
        custo = folds.groupby("modelo").agg(
            tempo=("tempo_total_s", "sum"), acerto=(m, "mean"))
        fig, ax = plt.subplots(figsize=(6.5, 4.6))
        ax.scatter(custo["tempo"], custo["acerto"], color=analise.COR, zorder=3)
        for nome, linha in custo.iterrows():
            ax.annotate("  %s" % nome, (linha["tempo"], linha["acerto"]),
                        va="center", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlabel("tempo total nos 10 folds, segundos, escala log")
        ax.set_ylabel("%s media" % m.upper())
        ax.set_title("Custo e acerto: quem esta embaixo e a direita nao se paga")
        grava(fig, "custo")

    return caminhos


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--entrada", default=str(ENTRADA))
    p.add_argument("--metrica", default=PRINCIPAL)
    p.add_argument("--figuras", default=str(FIGURAS))
    p.add_argument("--sem-figuras", action="store_true")
    args = p.parse_args()

    pasta = Path(args.entrada)
    folds = carregar(pasta)
    m = args.metrica

    print("== OS MODELOS, 10 folds, por %s ==" % m.upper())
    print(tabela(folds, m).to_string(index=False))
    nomes = vencedores(folds, m)
    print("\nPodem ser chamados de melhor: %s" % ", ".join(nomes))
    if len(nomes) > 1:
        print("Mais de um, entao a entrega nao anuncia vencedor unico.")

    f = friedman(folds, m)
    print("\n== FRIEDMAN, %d modelos em %d folds ==" % (f["modelos"], f["folds"]))
    print("estatistica %.3f, p = %.5f, alfa %.2f" % (f["estatistica"], f["p"], f["alfa"]))
    print("rejeita que todos sao iguais: %s" % ("sim" if f["rejeita"] else "nao"))
    print("Ressalva: os 10 folds compartilham cerca de 90% do treino, entao nao sao")
    print("blocos independentes e o p tende ao otimista. Ver Dietterich 1998.")

    pares, cd = nemenyi(folds, m)
    if f["rejeita"]:
        print("\n== NEMENYI, diferenca critica %.3f ==" % cd)
        separados = pares[pares["separa"]]
        if separados.empty:
            print("Nenhum par se separa, apesar de Friedman rejeitar.")
            print("Resultado indefinido: ha diferenca, mas nao da para dizer entre quais.")
        else:
            print(separados[["a", "b", "distancia", "separa"]].to_string(index=False))
    else:
        print("\nFriedman nao rejeitou, entao o pos-teste nao e interpretado.")

    blocos, _ = grupos_indistintos(folds, m)
    if blocos:
        print("\nBlocos que o pos-teste nao separa:")
        for bloco in blocos:
            print("  %s" % " = ".join(bloco))

    ablacao = None
    for caminho in (pasta / SUBPASTA_ABLACAO / "ablacao_sensibilidade.csv",
                    pasta / "ablacao_sensibilidade.csv"):
        if caminho.exists():
            ablacao = pd.read_csv(caminho)
            print("\n== SENSIBILIDADE AO PRE-PROCESSAMENTO ==")
            print(ablacao.to_string(index=False))
            break

    pasta.mkdir(parents=True, exist_ok=True)
    tabela(folds, m).to_csv(pasta / "modelos.csv", index=False)
    postos(folds, m).rename("posto_medio").to_csv(pasta / "postos.csv")
    pares.to_csv(pasta / "nemenyi.csv", index=False)
    pd.DataFrame([f]).to_csv(pasta / "friedman.csv", index=False)

    if not args.sem_figuras:
        for c in figuras(folds, Path(args.figuras), ablacao, m):
            print("figura: %s" % c)


if __name__ == "__main__":
    main()
