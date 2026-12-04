# -*- coding: utf-8 -*-
"""Interpretabilidade do projeto final: em que cada modelo se apoia para decidir.

Executar:
  python src/interpretar_final.py                      todos os modelos de melhores.json
  python src/interpretar_final.py --modelos floresta   so os modelos pedidos
  python src/interpretar_final.py --repeticoes 5 --sem-figuras

Tres leituras, que se completam.

Importancia por permutacao, nos folds externos. Em cada fold o modelo e
ajustado no treino e, no teste, cada atributo tem os valores embaralhados entre
os filmes; o quanto a AUC cai e o quanto o modelo dependia dele. A conta e feita
sobre as 18 colunas originais, antes de qualquer encoding, entao a importancia
de distribuidora e uma so, tenha ela virado uma coluna ou oitenta. E o unico
criterio que vale igual para os oito modelos, inclusive kNN e MLP, que nao tem
importancia propria. Medida no fold de teste, nunca no treino, porque no treino
uma arvore funda parece depender de tudo o que decorou.

A arvore desenhada. A arvore de decisao com o hiperparametro escolhido,
ajustada na base inteira so para ser lida: e o unico dos oito modelos cuja regra
cabe numa figura. Os primeiros niveis mostram os cortes que mais separam, e e
deles que a figura trata; a regra completa vai em texto.

Coeficientes da logistica, os que a execucao oficial gravou em
coeficientes_logistica.csv. Com as colunas padronizadas, o tamanho do
coeficiente diz quanto a chance de sucesso muda por desvio-padrao do atributo,
mantidos os outros. Somados por atributo, os modulos dos coeficientes viram uma
segunda ordem de importancia, de outro tipo: a do modelo linear, que nao ve
interacao. Onde ela concorda com a permutacao dos modelos de arvore, o sinal e
simples; onde discorda, o modelo de arvore esta usando interacao ou limiar.

Uma ressalva que vale para as tres: atributos correlacionados dividem a
importancia. Embaralhar filmes_diretor_antes pouco importa se
experiencia_da_direcao, que diz quase o mesmo, continua intacto.

Le reports/final/folds.csv, melhores.json e coeficientes_logistica.csv, da
execucao oficial.
Grava em reports/final/interpretacao/ e as figuras fig-lf-* em
reports/figuras/final/.
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2.analise import CINZA, COR, COR2  # noqa: E402
from e2.base import ATRIBUTOS, NOMINAIS, RAIZ, SEMENTE, carregar_xy  # noqa: E402
from e2.metricas import PRINCIPAL  # noqa: E402
from final import oficial  # noqa: E402

SAIDA = RAIZ / "reports" / "final" / "interpretacao"
FIGURAS = RAIZ / "reports" / "figuras" / "final"
COEFICIENTES = RAIZ / "reports" / "final" / "coeficientes_logistica.csv"
REPETICOES = 10
# niveis da arvore que entram na figura; abaixo disso as caixas ficam ilegiveis
NIVEIS_DESENHADOS = 3
NIVEIS_EM_TEXTO = 6
# pontos com nome na figura logistica contra permutacao, pelos dois eixos
ROTULADOS = 5
PREFIXO_INDICADORA = "missingindicator_"


# ---------------------------------------------------------------------------
# Importancia por permutacao
# ---------------------------------------------------------------------------

def permutacao(pipeline, X, y, pares, repeticoes=REPETICOES):
    """Queda de AUC ao embaralhar cada atributo, no teste de cada fold externo."""
    linhas = []
    for f, (treino, teste) in enumerate(pares):
        modelo = clone(pipeline).fit(X.iloc[treino], y.iloc[treino])
        r = permutation_importance(modelo, X.iloc[teste], y.iloc[teste],
                                   scoring=PRINCIPAL, n_repeats=repeticoes,
                                   random_state=SEMENTE, n_jobs=-1)
        for atributo, media, dp in zip(X.columns, r.importances_mean, r.importances_std):
            linhas.append({"fold": f, "atributo": atributo,
                           "importancia": media, "dp_repeticoes": dp})
    return pd.DataFrame(linhas)


def resumir(por_fold, valor="importancia"):
    """Media e desvio entre folds, por modelo e atributo, e o posto no modelo."""
    tabela = (por_fold.groupby(["modelo", "atributo"])[valor]
              .agg(media="mean", dp=lambda s: s.std(ddof=1)).reset_index())
    tabela["posto"] = (tabela.groupby("modelo")["media"]
                       .rank(ascending=False, method="min").astype(int))
    return tabela.sort_values(["modelo", "posto"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Nomes das colunas que chegam ao modelo
# ---------------------------------------------------------------------------

def nomes_de_saida(pipeline_ajustado, colunas):
    """Os nomes das colunas que chegam ao ultimo passo, na ordem em que chegam.

    O sampler nao transforma, so reamostra, e fica de fora da conta.
    """
    nomes = np.asarray(colunas, dtype=object)
    for _, passo in pipeline_ajustado.steps[:-1]:
        if passo == "passthrough" or hasattr(passo, "fit_resample"):
            continue
        nomes = passo.get_feature_names_out(nomes)
    return [str(n) for n in nomes]


def legivel(nome):
    """Tira o prefixo do ColumnTransformer: remainder__ano vira ano."""
    return nome.split("__", 1)[1] if "__" in nome else nome


def atributo_de(nome):
    """O atributo original de onde a coluna saiu.

    Indicadora de ausencia volta para o atributo que ela indica, e a dummy do
    one-hot volta para a nominal que a gerou. Componente de PCA nao volta para
    atributo nenhum, e isso e erro, nao NaN: misturaria todos.
    """
    nome = legivel(nome)
    if nome.startswith(PREFIXO_INDICADORA):
        nome = nome[len(PREFIXO_INDICADORA):]
    if nome in ATRIBUTOS:
        return nome
    candidatos = [a for a in NOMINAIS if nome.startswith(a + "_")]
    if not candidatos:
        raise ValueError("a coluna %s nao vem de um atributo original" % nome)
    return max(candidatos, key=len)


# ---------------------------------------------------------------------------
# Coeficientes da logistica
# ---------------------------------------------------------------------------

def agregar_coeficientes(tabela, atributos=ATRIBUTOS):
    """Soma dos modulos dos coeficientes de cada atributo original, por fold.

    Recebe uma linha por fold e coluna, com as colunas fold, coluna e coef.
    Soma porque um atributo que virou varias colunas, as dummies de uma nominal
    ou o valor e a indicadora de um historico, age pelo conjunto delas. O sinal
    so e reportado quando o atributo tem uma coluna so; com varias, ele depende
    da categoria e nao resume nada.
    """
    tabela = tabela.assign(atributo=tabela["coluna"].map(atributo_de))
    linhas = []
    for fold, sub in tabela.groupby("fold"):
        por_atributo = sub.groupby("atributo").agg(
            coef_abs=("coef", lambda c: float(np.abs(c).sum())),
            colunas=("coef", "size"),
            coef=("coef", lambda c: float(c.iloc[0]) if len(c) == 1 else np.nan))
        por_atributo = por_atributo.reindex(pd.Index(list(atributos), name="atributo"))
        linhas.append(por_atributo.reset_index().assign(fold=fold))
    return pd.concat(linhas, ignore_index=True)


def coeficientes_por_atributo(pipeline_ajustado, colunas):
    """Os coeficientes de uma logistica ja ajustada, somados por atributo."""
    modelo = pipeline_ajustado.steps[-1][1]
    if not hasattr(modelo, "coef_"):
        raise ValueError("o ultimo passo nao tem coeficientes")
    nomes = nomes_de_saida(pipeline_ajustado, colunas)
    coef = np.ravel(modelo.coef_)
    if len(coef) != len(nomes):
        raise ValueError("%d coeficientes para %d colunas" % (len(coef), len(nomes)))
    tabela = pd.DataFrame({"fold": 0, "coluna": nomes, "coef": coef})
    return agregar_coeficientes(tabela, colunas).drop(columns="fold")


def coeficientes_oficiais(caminho=COEFICIENTES):
    """Os coeficientes que a execucao oficial gravou, somados por atributo.

    Sao os da logistica escolhida pela busca aninhada em cada fold externo, e
    nao de um reajuste com o hiperparametro consolidado: a comparacao usa o
    mesmo modelo que a tabela de resultados avaliou.
    """
    bruto = pd.read_csv(oficial.exigir(caminho))
    bruto = bruto[bruto["modelo"] == "logistica"]
    tabela = bruto.rename(columns={"atributo": "coluna", "coeficiente": "coef"})
    return agregar_coeficientes(tabela[["fold", "coluna", "coef"]])


def comparar(importancia, coef):
    """Spearman entre a ordem da permutacao de cada modelo e a dos coeficientes.

    Com 18 atributos o teste tem poder razoavel, mas a correlacao entre os
    atributos faz as duas ordens dividirem importancia de jeitos diferentes; um
    rho baixo pode vir dai e nao de o modelo usar outra coisa.
    """
    referencia = coef.groupby("atributo")["coef_abs"].mean()
    linhas = []
    for nome, sub in importancia.groupby("modelo"):
        perm = sub.set_index("atributo")["media"].reindex(referencia.index)
        rho, p = spearmanr(perm, referencia)
        topo_perm = set(perm.nlargest(5).index)
        topo_coef = set(referencia.nlargest(5).index)
        linhas.append({"modelo": nome, "spearman": rho, "p": p,
                       "em_comum_entre_os_5_primeiros": len(topo_perm & topo_coef)})
    return pd.DataFrame(linhas).sort_values("spearman", ascending=False)


# ---------------------------------------------------------------------------
# A arvore desenhada
# ---------------------------------------------------------------------------

def arvore_na_base_inteira(pipeline, X, y):
    """A arvore ajustada em todos os filmes, e os nomes legiveis das colunas."""
    modelo = clone(pipeline).fit(X, y)
    nomes = [legivel(n) for n in nomes_de_saida(modelo, X.columns)]
    return modelo, nomes


def regras_em_texto(modelo, nomes, niveis=NIVEIS_EM_TEXTO):
    from sklearn.tree import export_text
    return export_text(modelo.steps[-1][1], feature_names=nomes, max_depth=niveis,
                       show_weights=True, decimals=3)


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


def figura_importancia(importancia, destino=FIGURAS):
    """Mapa de calor atributo por modelo, na ordem do posto medio entre modelos."""
    plt = _estilo()
    tabela = importancia.pivot(index="atributo", columns="modelo", values="media")
    postos = importancia.pivot(index="atributo", columns="modelo", values="posto")
    ordem = postos.mean(axis=1).sort_values().index
    tabela = tabela.loc[ordem]
    fig, ax = plt.subplots(figsize=(1.1 * tabela.shape[1] + 3.5, 0.36 * len(ordem) + 1.5))
    limite = np.nanmax(np.abs(tabela.to_numpy()))
    im = ax.imshow(tabela.to_numpy(), cmap="RdBu", vmin=-limite, vmax=limite, aspect="auto")
    ax.set_xticks(range(tabela.shape[1]), tabela.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(ordem)), ordem)
    for i in range(tabela.shape[0]):
        for j in range(tabela.shape[1]):
            ax.text(j, i, ("%.3f" % tabela.iat[i, j]).replace(".", ","),
                    ha="center", va="center", fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=.7, label="queda média de AUC ao embaralhar")
    ax.set_title("Importância por permutação nos folds externos", loc="left",
                 fontweight="bold")
    return _salva(plt, fig, destino, "importancia")


def figura_logistica(importancia, coef, destino=FIGURAS):
    """Coeficiente da logistica contra a permutacao media dos outros modelos."""
    plt = _estilo()
    ref = coef.groupby("atributo")["coef_abs"].mean()
    media = importancia.groupby("atributo")["media"].mean().reindex(ref.index)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(ref, media, color=COR, zorder=3)
    # no canto de baixo os pontos se amontoam; o nome vai so nos que se destacam
    destaque = set(media.nlargest(ROTULADOS).index) | set(ref.nlargest(ROTULADOS).index)
    for atributo in sorted(destaque):
        ax.annotate(atributo, (ref[atributo], media[atributo]), xytext=(4, 2),
                    textcoords="offset points", fontsize=7, color=CINZA)
    ax.axhline(0, color=COR2, lw=.8)
    ax.set_xlabel("soma dos |coeficientes| da logística, média dos folds")
    ax.set_ylabel("queda de AUC ao embaralhar, média dos modelos")
    ax.set_title("O modelo linear e a permutação apontam os mesmos atributos?",
                 loc="left", fontweight="bold")
    return _salva(plt, fig, destino, "logistica-vs-permutacao")


def traduzir_no(texto):
    """O texto de um no do plot_tree em portugues e com virgula decimal.

    O ponto-e-virgula separa as duas proporcoes, que com virgula decimal ficariam
    ambiguas; o "(...)" dos ramos cortados fica como esta.
    """
    if texto.strip() == "(...)":
        return texto
    for de, para in (("samples", "filmes"), ("value", "proporção"), ("class", "classe"),
                     (", ", "; "), (".", ","), ("True", "sim"), ("False", "não")):
        texto = texto.replace(de, para)
    return texto


def figura_arvore(modelo, nomes, destino=FIGURAS, niveis=NIVEIS_DESENHADOS):
    """Os primeiros niveis da arvore ajustada na base inteira."""
    from sklearn.tree import plot_tree
    plt = _estilo()
    fig, ax = plt.subplots(figsize=(19, 7.5))
    caixas = plot_tree(modelo.steps[-1][1], max_depth=niveis, feature_names=nomes,
                       class_names=["fracasso", "sucesso"], filled=True, impurity=False,
                       proportion=True, rounded=True, precision=2, fontsize=8, ax=ax)
    for caixa in caixas:
        caixa.set_text(traduzir_no(caixa.get_text()))
    ax.set_title("Árvore de decisão com o hiperparâmetro escolhido, primeiros %d níveis"
                 % niveis, loc="left", fontweight="bold")
    return _salva(plt, fig, destino, "arvore")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--modelos", nargs="*", default=None)
    p.add_argument("--repeticoes", type=int, default=REPETICOES)
    p.add_argument("--sem-figuras", action="store_true")
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    X, y, _ = carregar_xy()
    try:
        pares = oficial.folds(n_filmes=len(y))
        pipelines, pulados = oficial.selecionados(args.modelos)
    except oficial.FaltaArquivo as e:
        sys.exit(str(e))
    for p_ in pulados:
        print("pulado: %s (%s)" % (p_["modelo"], p_["motivo"]))
    if not pipelines:
        sys.exit("nenhum modelo com hiperparametro gravado")
    SAIDA.mkdir(parents=True, exist_ok=True)
    caminhos = []

    por_fold = []
    for nome, pipe in pipelines.items():
        por_fold.append(permutacao(pipe, X, y, pares, args.repeticoes).assign(modelo=nome))
        print("  %-10s permutacao ok" % nome)
    por_fold = pd.concat(por_fold, ignore_index=True)
    importancia = resumir(por_fold)
    por_fold.to_csv(SAIDA / "permutacao_por_fold.csv", index=False)
    importancia.to_csv(SAIDA / "permutacao.csv", index=False)
    importancia.pivot(index="atributo", columns="modelo", values="posto").to_csv(
        SAIDA / "permutacao_postos.csv")
    if not args.sem_figuras:
        caminhos.append(figura_importancia(importancia))

    if COEFICIENTES.exists():
        coef = coeficientes_oficiais()
        coef.to_csv(SAIDA / "logistica_coeficientes_por_fold.csv", index=False)
        coef.groupby("atributo")[["coef_abs", "coef"]].agg(["mean", "std"]).to_csv(
            SAIDA / "logistica_coeficientes.csv")
        comparar(importancia, coef).to_csv(SAIDA / "logistica_vs_permutacao.csv", index=False)
        if not args.sem_figuras:
            caminhos.append(figura_logistica(importancia, coef))
    else:
        print("sem coeficientes_logistica.csv: a comparacao com os coeficientes fica de fora")

    if "arvore" in pipelines:
        modelo, nomes = arvore_na_base_inteira(pipelines["arvore"], X, y)
        (SAIDA / "arvore_regras.txt").write_text(regras_em_texto(modelo, nomes),
                                                 encoding="utf-8")
        if not args.sem_figuras:
            caminhos.append(figura_arvore(modelo, nomes))

    pd.DataFrame(pulados, columns=["modelo", "motivo"]).to_csv(
        SAIDA / "pulados.csv", index=False)
    print("gravado em %s" % SAIDA.relative_to(RAIZ).as_posix())
    for c in caminhos:
        print("figura: %s" % c.relative_to(RAIZ).as_posix())


if __name__ == "__main__":
    main()
