# -*- coding: utf-8 -*-
"""Curvas ROC medias e matrizes de confusao medias dos oito modelos.

Executar: python src/figuras_final.py

Nada aqui e reajustado: as curvas e as matrizes sao as que a execucao oficial
gravou fold a fold, e este script so as junta. Assim a figura mostra exatamente
os modelos da tabela de resultados, com o hiperparametro escolhido em cada fold
pela busca aninhada.

O QUE SE ESPERA DE CADA ARQUIVO, EM reports/final/
  roc_por_fold.csv        modelo, fold, fpr, tpr: um ponto da curva por linha,
                          na saida de sklearn.metrics.roc_curve no teste do fold
  matrizes_confusao.csv   modelo, fold, vn, fp, fn, vp: uma matriz por linha,
                          contada no teste do fold com o corte em 0,5

COMO A MEDIA E FEITA
A curva media e a media vertical: cada curva de fold e interpolada numa grade
comum de taxa de falso positivo e a taxa de verdadeiro positivo e media ponto a
ponto, com a faixa de um desvio entre folds. A AUC da legenda e a media das AUC
de cada fold, e nao a area da curva media, porque e a primeira que a tabela de
resultados reporta.

A matriz media e a media das contagens de cada fold, cerca de 259 filmes. Ao
lado de cada contagem vai a proporcao da linha, que e a revocacao de cada
classe: e ela que mostra quantos dos sucessos verdadeiros o modelo encontrou.

Grava as tabelas medias em reports/final/interpretacao/ e as figuras
fig-lf-roc, fig-lf-roc-folds e fig-lf-matrizes em reports/figuras/final/.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2.analise import CINZA  # noqa: E402
from e2.base import RAIZ  # noqa: E402
from final import oficial  # noqa: E402

ENTRADA = RAIZ / "reports" / "final"
SAIDA = ENTRADA / "interpretacao"
FIGURAS = RAIZ / "reports" / "figuras" / "final"

COLUNAS_ROC = ["modelo", "fold", "fpr", "tpr"]
COLUNAS_MATRIZ = ["modelo", "fold", "vn", "fp", "fn", "vp"]
GRADE_FPR = np.linspace(0, 1, 201)


def ler(caminho, colunas):
    tabela = pd.read_csv(oficial.exigir(caminho))
    faltando = [c for c in colunas if c not in tabela.columns]
    if faltando:
        raise ValueError("%s sem as colunas %s" % (caminho.name, faltando))
    return tabela


# ---------------------------------------------------------------------------
# ROC
# ---------------------------------------------------------------------------

def auc_do_fold(curva):
    """Area sob a curva de um fold, pela regra do trapezio nos pontos gravados."""
    curva = curva.sort_values(["fpr", "tpr"])
    return float(auc(curva["fpr"], curva["tpr"]))


def interpolar(curva, grade=GRADE_FPR):
    """A curva do fold lida na grade comum de fpr.

    Em fpr igual a zero a curva pode subir na vertical; a interpolacao pega o
    ultimo ponto de cada fpr, e a curva comeca sempre em zero.
    """
    curva = curva.sort_values(["fpr", "tpr"])
    tpr = np.interp(grade, curva["fpr"], curva["tpr"])
    tpr[0] = 0.0
    return tpr


def roc_media(roc, grade=GRADE_FPR):
    """Por modelo: a curva media, o desvio entre folds e a AUC de cada fold."""
    curvas, aucs = [], []
    for (modelo, fold), curva in roc.groupby(["modelo", "fold"]):
        curvas.append(pd.DataFrame({"modelo": modelo, "fold": fold, "fpr": grade,
                                    "tpr": interpolar(curva, grade)}))
        aucs.append({"modelo": modelo, "fold": fold, "auc": auc_do_fold(curva)})
    curvas = pd.concat(curvas, ignore_index=True)
    media = (curvas.groupby(["modelo", "fpr"])["tpr"]
             .agg(tpr_media="mean", tpr_dp=lambda s: s.std(ddof=1)).reset_index())
    return media, pd.DataFrame(aucs)


# ---------------------------------------------------------------------------
# Matriz de confusao
# ---------------------------------------------------------------------------

def matriz_media(matrizes):
    """Media e desvio das quatro contagens por modelo, e as proporcoes da linha.

    Confere antes que todo modelo foi contado no mesmo numero de filmes: uma
    diferenca aqui quer dizer fold faltando, e a media sairia de bases diferentes.
    """
    totais = matrizes.assign(n=matrizes[["vn", "fp", "fn", "vp"]].sum(axis=1)) \
        .groupby("modelo")["n"].sum()
    if totais.nunique() != 1:
        raise ValueError("modelos contados em numeros diferentes de filmes: %s"
                         % totais.to_dict())
    celulas = ["vn", "fp", "fn", "vp"]
    media = matrizes.groupby("modelo")[celulas].agg(["mean", "std"])
    media.columns = ["%s_%s" % (c, "media" if e == "mean" else "dp") for c, e in media.columns]
    media = media.reset_index()
    negativos = media["vn_media"] + media["fp_media"]
    positivos = media["fn_media"] + media["vp_media"]
    media["especificidade"] = media["vn_media"] / negativos
    media["revocacao"] = media["vp_media"] / positivos
    media["precisao"] = media["vp_media"] / (media["vp_media"] + media["fp_media"])
    media["filmes_por_fold"] = negativos + positivos
    media["filmes_no_total"] = media["modelo"].map(totais)
    return media


# ---------------------------------------------------------------------------
# Figuras
# ---------------------------------------------------------------------------

def _estilo():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .25, "grid.linewidth": .6})
    return plt


def _virgula(fig):
    """Virgula decimal nos eixos numericos, como no texto do relatorio.

    So troca o formatador padrao: eixo com rotulo de categoria fica como esta.
    """
    from matplotlib import ticker
    formato = ticker.FuncFormatter(lambda v, _: ("%g" % v).replace(".", ","))
    for ax in fig.axes:
        for eixo in (ax.xaxis, ax.yaxis):
            if type(eixo.get_major_formatter()) is ticker.ScalarFormatter:
                eixo.set_major_formatter(formato)


def _salva(plt, fig, destino, nome):
    destino.mkdir(parents=True, exist_ok=True)
    caminho = destino / ("fig-lf-%s.png" % nome)
    _virgula(fig)
    fig.tight_layout()
    fig.savefig(caminho, bbox_inches="tight")
    plt.close(fig)
    return caminho


def _num(valor, casas=3):
    """Numero com virgula decimal, como no texto do relatorio."""
    return ("%.*f" % (casas, valor)).replace(".", ",")


def _ordem(aucs):
    """Os modelos da maior para a menor AUC media, a ordem de todas as figuras."""
    return list(aucs.groupby("modelo")["auc"].mean().sort_values(ascending=False).index)


def _grade(plt, n, largura=3.2, altura=3.0):
    colunas = min(4, n)
    linhas = int(np.ceil(n / colunas))
    fig, axes = plt.subplots(linhas, colunas, figsize=(largura * colunas, altura * linhas),
                             squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def figuras(media, aucs, matrizes, destino=FIGURAS):
    plt = _estilo()
    ordem = _ordem(aucs)
    cores = plt.get_cmap("tab10")
    resumo_auc = aucs.groupby("modelo")["auc"].agg(["mean", lambda s: s.std(ddof=1)])
    resumo_auc.columns = ["media", "dp"]
    caminhos = []

    # 1. as curvas medias juntas, para comparar
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for i, modelo in enumerate(ordem):
        sub = media[media["modelo"] == modelo]
        ax.plot(sub["fpr"], sub["tpr_media"], color=cores(i % 10), lw=1.5,
                label="%s  %s ± %s" % (modelo, _num(resumo_auc.loc[modelo, "media"]),
                                       _num(resumo_auc.loc[modelo, "dp"])))
    ax.plot([0, 1], [0, 1], ls="--", color=CINZA, lw=1, label="acaso  0,500")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("taxa de falso positivo, fracassos previstos como sucesso")
    ax.set_ylabel("taxa de verdadeiro positivo, sucessos encontrados")
    ax.set_title("Curvas ROC médias nos 10 folds", loc="left", fontweight="bold")
    ax.legend(title="AUC média ± desvio", frameon=False, fontsize=8, loc="lower right")
    caminhos.append(_salva(plt, fig, destino, "roc"))

    # 2. uma curva por modelo, com a faixa de um desvio entre folds
    fig, axes = _grade(plt, len(ordem))
    for i, (ax, modelo) in enumerate(zip(axes, ordem)):
        sub = media[media["modelo"] == modelo]
        baixo = np.clip(sub["tpr_media"] - sub["tpr_dp"], 0, 1)
        alto = np.clip(sub["tpr_media"] + sub["tpr_dp"], 0, 1)
        ax.fill_between(sub["fpr"], baixo, alto, color=cores(i % 10), alpha=.2, lw=0)
        ax.plot(sub["fpr"], sub["tpr_media"], color=cores(i % 10), lw=1.5)
        ax.plot([0, 1], [0, 1], ls="--", color=CINZA, lw=.8)
        ax.set_title("%s, AUC %s" % (modelo, _num(resumo_auc.loc[modelo, "media"])),
                     loc="left", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
    fig.suptitle("Curva ROC média e faixa de um desvio entre os 10 folds", x=.01,
                 ha="left", fontweight="bold")
    caminhos.append(_salva(plt, fig, destino, "roc-folds"))

    # 3. as matrizes medias, contagem e proporcao da linha
    fig, axes = _grade(plt, len(ordem), largura=3.0, altura=2.9)
    rotulos = ["fracasso", "sucesso"]
    for ax, modelo in zip(axes, ordem):
        linha = matrizes.set_index("modelo").loc[modelo]
        m = np.array([[linha["vn_media"], linha["fp_media"]],
                      [linha["fn_media"], linha["vp_media"]]])
        proporcao = m / m.sum(axis=1, keepdims=True)
        ax.imshow(proporcao, cmap="Blues", vmin=0, vmax=1)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, "%.1f\n%.0f%%" % (m[r, c], 100 * proporcao[r, c]),
                        ha="center", va="center", fontsize=9,
                        color="white" if proporcao[r, c] > .6 else "black")
        ax.set_xticks([0, 1], rotulos)
        ax.set_yticks([0, 1], rotulos)
        ax.set_xlabel("previsto")
        ax.set_ylabel("real")
        ax.grid(False)
        ax.set_title(modelo, loc="left", fontsize=9)
    fig.suptitle("Matriz de confusão média por fold, contagem e proporção da linha",
                 x=.01, ha="left", fontweight="bold")
    caminhos.append(_salva(plt, fig, destino, "matrizes"))
    return caminhos


def main():
    try:
        roc = ler(ENTRADA / "roc_por_fold.csv", COLUNAS_ROC)
        matrizes = ler(ENTRADA / "matrizes_confusao.csv", COLUNAS_MATRIZ)
    except oficial.FaltaArquivo as e:
        sys.exit(str(e))
    media, aucs = roc_media(roc)
    medias = matriz_media(matrizes)

    SAIDA.mkdir(parents=True, exist_ok=True)
    media.to_csv(SAIDA / "roc_media.csv", index=False)
    aucs.to_csv(SAIDA / "roc_auc_por_fold.csv", index=False)
    medias.to_csv(SAIDA / "matrizes_medias.csv", index=False)
    print("gravado em %s" % SAIDA.relative_to(RAIZ).as_posix())
    for c in figuras(media, aucs, medias):
        print("figura: %s" % c.relative_to(RAIZ).as_posix())


if __name__ == "__main__":
    main()
