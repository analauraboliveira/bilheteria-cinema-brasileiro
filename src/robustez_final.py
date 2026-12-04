# -*- coding: utf-8 -*-
"""Robustez do projeto final: o resultado dos 10 folds vale fora deles?

Executar:
  python src/robustez_final.py                    todos os modelos de melhores.json
  python src/robustez_final.py --modelos arvore   so os modelos pedidos
  python src/robustez_final.py --sem-figuras

As tres checagens sao as da Entrega 2, de e2.robustez, e aqui elas nao sao
reescritas: la elas variavam o pre-processamento com o kNN fixo, aqui variam o
modelo, cada um no melhor pipeline que a busca aninhada escolheu.

  - temporal: treina ate 2017 e testa de 2018 em diante, a validacao que a E1
    defendeu e que a decisao D11 deixou como teste de robustez;
  - limiar: troca o alvo de P75 para P50 e P90 nos mesmos 10 folds, e mede se a
    ordem dos modelos muda com o corte;
  - genero: separa o acerto em ficcao e documentario, porque quase nenhum
    documentario e sucesso e um modelo pode estar so reconhecendo o genero.

O hiperparametro fica o escolhido em P75 com todos os anos. Na checagem temporal
isso e uma vantagem pequena para o modelo, ja que a escolha viu filmes de 2018 em
diante; ela vale igual para os oito, e o relatorio a registra como limitacao.

Le reports/final/folds.csv e reports/final/melhores.json, da execucao oficial.
Grava em reports/final/robustez/ e as figuras fig-lf-robustez-* em
reports/figuras/final/.
"""

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e2 import robustez as rb  # noqa: E402
from e2.analise import CINZA, COR, COR2  # noqa: E402
from e2.base import RAIZ, carregar_xy  # noqa: E402
from e2.metricas import PRINCIPAL, SCORING  # noqa: E402
from final import oficial  # noqa: E402

SAIDA = RAIZ / "reports" / "final" / "robustez"
FIGURAS = RAIZ / "reports" / "figuras" / "final"
QUANTIS = [0.50, 0.75, 0.90]


def avaliar(pipelines, pares, base):
    """As tres checagens para cada modelo. Devolve as tres tabelas cruas."""
    X, y, ano = base[0.75]
    temp, lim, gen = [], [], []
    for nome, pipe in pipelines.items():
        temp.append({"modelo": nome, **rb.temporal(pipe, X, y, ano)})
        gen += [{"modelo": nome, **g} for g in rb.por_genero(pipe, X, y, pares)]
        for q in QUANTIS:
            Xq, yq, _ = base[q]
            lim += [{"modelo": nome, "quantil": q, **f}
                    for f in rb.por_fold(pipe, Xq, yq, pares)]
        print("  %-10s temporal AUC %.3f" % (nome, temp[-1][PRINCIPAL]))
    return pd.DataFrame(temp), pd.DataFrame(lim), pd.DataFrame(gen)


def resumo_limiar(lim):
    """Media e desvio de cada metrica, por modelo e corte, e o posto no corte."""
    metricas = list(SCORING)
    tabela = lim.groupby(["modelo", "quantil"])[metricas].agg(["mean", "std"])
    tabela.columns = ["%s_%s" % (m, "media" if e == "mean" else "dp")
                      for m, e in tabela.columns]
    tabela = tabela.reset_index()
    tabela["posto"] = (tabela.groupby("quantil")[PRINCIPAL + "_media"]
                       .rank(ascending=False).astype(int))
    prevalencia = lim.groupby(["modelo", "quantil"])["prevalencia_teste"].mean()
    return tabela.merge(prevalencia.rename("prevalencia").reset_index(),
                        on=["modelo", "quantil"])


def com_otimismo(temp, lim):
    """Junta a AUC dos 10 folds em P75 a temporal e calcula a diferenca.

    Os 10 folds aqui usam o hiperparametro fixo, nao a busca aninhada, para que
    as duas colunas comparem o mesmo pipeline sob dois protocolos.
    """
    cv = (lim[lim["quantil"] == 0.75].groupby("modelo")[PRINCIPAL].mean()
          .rename(PRINCIPAL + "_10fold"))
    temp = temp.merge(cv, on="modelo")
    temp["otimismo_10fold"] = temp[PRINCIPAL + "_10fold"] - temp[PRINCIPAL]
    return temp.sort_values(PRINCIPAL, ascending=False)


def correlacao_entre_cortes(lim):
    """Spearman entre a ordem dos modelos em P50, P75 e P90.

    Reaproveita e2.robustez, que agrupa por id; aqui o id e o nome do modelo.
    Com oito modelos o teste tem pouco poder, e o p sai junto para que ninguem
    leia um rho alto como prova.
    """
    return rb.correlacao_rankings(lim.rename(columns={"modelo": "id"}))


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


def figuras(temp, resumo, gen, destino=FIGURAS):
    """As tres figuras da robustez. Devolve os caminhos gravados."""
    plt = _estilo()
    caminhos = []

    # 1. AUC nos 10 folds contra AUC no futuro; abaixo da diagonal, otimismo
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(temp[PRINCIPAL + "_10fold"], temp[PRINCIPAL], color=COR, zorder=3)
    for _, r in temp.iterrows():
        ax.annotate(r["modelo"], (r[PRINCIPAL + "_10fold"], r[PRINCIPAL]),
                    xytext=(4, 3), textcoords="offset points", fontsize=8)
    valores = pd.concat([temp[PRINCIPAL + "_10fold"], temp[PRINCIPAL]])
    lo, hi = valores.min() - 0.02, valores.max() + 0.02
    ax.plot([lo, hi], [lo, hi], ls="--", color=CINZA, lw=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("AUC nos 10 folds, alvo P75")
    ax.set_ylabel("AUC temporal, treino até %d e teste depois" % rb.ULTIMO_ANO_TREINO)
    ax.set_title("Abaixo da diagonal, os 10 folds são otimistas", loc="left",
                 fontweight="bold")
    caminhos.append(_salva(plt, fig, destino, "robustez-temporal"))

    # 2. AUC de cada modelo nos tres cortes, com o desvio entre folds
    fig, ax = plt.subplots(figsize=(7, 4.5))
    cores = plt.get_cmap("tab10")
    for i, (nome, sub) in enumerate(resumo.groupby("modelo")):
        sub = sub.sort_values("quantil")
        ax.errorbar(range(len(sub)), sub[PRINCIPAL + "_media"], yerr=sub[PRINCIPAL + "_dp"],
                    marker="o", capsize=3, lw=1.2, color=cores(i % 10), label=nome)
    ax.set_xticks(range(len(QUANTIS)), ["P%d" % round(q * 100) for q in QUANTIS])
    ax.set_xlabel("corte do alvo, percentil do público do ano anterior")
    ax.set_ylabel("AUC média nos 10 folds")
    ax.set_title("A ordem dos modelos muda com o corte?", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    caminhos.append(_salva(plt, fig, destino, "robustez-limiar"))

    # 3. revocacao e AUC por genero, lado a lado
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.45 * gen["modelo"].nunique() + 1.8),
                             sharey=True)
    ordem = sorted(gen["modelo"].unique())
    for ax, metrica, titulo in zip(axes, ["recall", PRINCIPAL], ["revocação", "AUC"]):
        tabela = gen.pivot(index="modelo", columns="genero", values=metrica).loc[ordem]
        altura = 0.38
        for j, (genero, cor) in enumerate(zip(rb.GENEROS, [COR, COR2])):
            ax.barh([k + (j - 0.5) * altura for k in range(len(ordem))],
                    tabela[genero], height=altura, color=cor, label=genero)
        ax.set_yticks(range(len(ordem)), ordem)
        ax.set_xlim(0, 1)
        ax.set_title(titulo, loc="left", fontweight="bold")
    axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle("Acerto por gênero, cada filme previsto pelo fold que não o viu",
                 x=.01, ha="left")
    caminhos.append(_salva(plt, fig, destino, "robustez-genero"))
    return caminhos


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--modelos", nargs="*", default=None)
    p.add_argument("--sem-figuras", action="store_true")
    args = p.parse_args()
    warnings.filterwarnings("ignore")

    base = {q: carregar_xy(quantil=q) for q in QUANTIS}
    try:
        pares = oficial.folds(n_filmes=len(base[0.75][1]))
        pipelines, pulados = oficial.selecionados(args.modelos)
    except oficial.FaltaArquivo as e:
        sys.exit(str(e))
    for p_ in pulados:
        print("pulado: %s (%s)" % (p_["modelo"], p_["motivo"]))
    if not pipelines:
        sys.exit("nenhum modelo com hiperparametro gravado")

    print("%d modelos, %d folds" % (len(pipelines), len(pares)))
    temp, lim, gen = avaliar(pipelines, pares, base)
    temp = com_otimismo(temp, lim)
    resumo = resumo_limiar(lim)

    SAIDA.mkdir(parents=True, exist_ok=True)
    temp.to_csv(SAIDA / "temporal.csv", index=False)
    lim.to_csv(SAIDA / "limiar_por_fold.csv", index=False)
    resumo.to_csv(SAIDA / "limiar.csv", index=False)
    correlacao_entre_cortes(lim).to_csv(SAIDA / "limiar_spearman.csv", index=False)
    gen.to_csv(SAIDA / "genero.csv", index=False)
    pd.DataFrame(pulados, columns=["modelo", "motivo"]).to_csv(
        SAIDA / "pulados.csv", index=False)
    print("gravado em %s" % SAIDA.relative_to(RAIZ).as_posix())

    if not args.sem_figuras:
        for c in figuras(temp, resumo, gen):
            print("figura: %s" % c.relative_to(RAIZ).as_posix())


if __name__ == "__main__":
    main()
