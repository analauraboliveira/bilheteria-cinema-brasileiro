# -*- coding: utf-8 -*-
"""Custo computacional por modelo, com ajuste e predicao medidos separados.

POR QUE SEPARAR AJUSTE DE PREDICAO
Porque os dois modelos que sao meus tem perfis opostos e a media esconderia
isso. O kNN nao ajusta nada: guarda a base e devolve. Toda a conta dele acontece
na predicao, onde precisa medir a distancia do caso novo a cada exemplo de
treino. A MLP faz o contrario, treino iterativo caro e predicao que e uma
sequencia de multiplicacoes de matriz. Um numero so por modelo somaria os dois e
diria que os dois custam parecido, quando o que decide qual deles cabe num uso
real e exatamente em qual das duas pontas o custo cai.

No uso deste trabalho, prever antes da estreia filme a filme, a predicao e que
acontece repetidas vezes. Por isso a tabela traz tambem o tempo por mil
predicoes, que e a unidade em que a pergunta "da para usar" se responde.

O QUE ESTE NUMERO E, E O QUE ELE NAO E
E tempo de parede numa maquina so, sem isolamento, com n_jobs=1 de proposito:
medir com paralelismo mediria o escalonador. Serve para comparar modelos entre
si na mesma rodada, que e o que o relatorio precisa. Nao serve como previsao de
quanto custaria noutra maquina, e o ambiente fica gravado junto para que
ninguem leia a tabela como se servisse.

Cada modelo e medido com o pre-processamento que ele declara e com o
hiperparametro ajustado que a execucao oficial gravou, porque custo de
hiperparametro errado nao e o custo do modelo. Um modelo sem hiperparametro em
melhores.json e pulado e aparece no resumo como nao medido, pelo mesmo motivo da
ablacao: execucao parcial nunca pode ser lida como custo baixo.
"""

import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from e2 import base

from final.ablacao import MELHORES, SAIDA, modulos

# repeticoes da predicao dentro de cada fold. Uma passada so num conjunto de
# 259 filmes da tempo da ordem de milissegundos, e o relogio do sistema tem
# resolucao grossa demais para isso; repetir e dividir devolve digito confiavel
REPETICOES = 5

POR_MIL = 1000.0


def pipeline_de(modulo, params):
    """O pipeline que o modulo declara, com o hiperparametro ja ajustado."""
    p = modulo.pipeline()
    if params:
        p.set_params(**params)
    return p


def medir(modulo, params, X, y, pares, repeticoes=REPETICOES):
    """Ajuste e predicao de um modelo, fold a fold, cronometrados separados."""
    linhas = []
    for i, (treino, teste) in enumerate(pares):
        p = pipeline_de(modulo, params)
        Xtr, ytr = X.iloc[treino], y.iloc[treino]
        Xte = X.iloc[teste]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            inicio = time.perf_counter()
            p.fit(Xtr, ytr)
            ajuste = time.perf_counter() - inicio

            inicio = time.perf_counter()
            for _ in range(repeticoes):
                p.predict(Xte)
            predicao = (time.perf_counter() - inicio) / repeticoes
        linhas.append({"fold": i, "n_treino": len(treino), "n_teste": len(teste),
                       "ajuste_s": ajuste, "predicao_s": predicao,
                       "predicao_por_mil_s": predicao / len(teste) * POR_MIL})
    return pd.DataFrame(linhas)


def resumir(folds, modelo):
    """Uma linha por modelo, com media e desvio das duas pontas."""
    linha = {"modelo": modelo}
    for coluna in ("ajuste_s", "predicao_s", "predicao_por_mil_s"):
        linha["%s_media" % coluna] = float(folds[coluna].mean())
        linha["%s_dp" % coluna] = float(folds[coluna].std(ddof=1))
    total = linha["ajuste_s_media"] + linha["predicao_s_media"]
    linha["total_s_media"] = total
    # onde o custo cai. Perto de 1 e modelo que paga no treino, perto de 0 e
    # modelo que paga na predicao. E a coluna que a 4.4 le, nao as duas medias
    linha["fracao_no_ajuste"] = float(linha["ajuste_s_media"] / total) if total else float("nan")
    return linha


def ambiente():
    return {"python": sys.version.split()[0], "sklearn": sklearn.__version__,
            "plataforma": platform.platform(), "processador": platform.processor(),
            "numpy": np.__version__, "repeticoes_predicao": REPETICOES}


def rodar(modelos=None, destino=SAIDA, melhores=MELHORES, repeticoes=REPETICOES):
    """A tabela de custo dos modelos que tem hiperparametro gravado."""
    caminho = Path(melhores)
    ajustados = json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else {}

    disponiveis = modulos()
    alvos = modelos or sorted(disponiveis)
    # a base so e carregada se houver algo a medir. Montar a base e particionar
    # custa segundos, e uma execucao em que todo modelo e pulado nao tem por que
    # paga-los
    dados = None
    linhas, por_fold, pulados = [], [], []
    for nome in alvos:
        if nome not in disponiveis:
            pulados.append({"modelo": nome, "motivo": "modulo ausente"})
            continue
        if nome not in ajustados:
            pulados.append({"modelo": nome,
                            "motivo": "sem hiperparametro em melhores.json"})
            continue
        if dados is None:
            X, y, _ = base.carregar_xy()
            dados = (X, y, base.folds(n_splits=10))
        X, y, pares = dados
        folds = medir(disponiveis[nome], ajustados[nome], X, y, pares, repeticoes)
        linhas.append(resumir(folds, nome))
        por_fold.append(folds.assign(modelo=nome))
        print("  %-6s ajuste %7.3fs  predicao %7.4fs  %.0f%% no ajuste"
              % (nome, linhas[-1]["ajuste_s_media"], linhas[-1]["predicao_s_media"],
                 100 * linhas[-1]["fracao_no_ajuste"]))

    res = pd.DataFrame(linhas)
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    if not res.empty:
        res = res.sort_values("total_s_media", ascending=False).reset_index(drop=True)
        res.to_csv(destino / "custo_modelos.csv", index=False)
        pd.concat(por_fold, ignore_index=True).to_csv(
            destino / "custo_folds.csv", index=False)
        (destino / "custo_ambiente.json").write_text(
            json.dumps(ambiente(), indent=2, ensure_ascii=False), encoding="utf-8")
    if pulados:
        pd.DataFrame(pulados).to_csv(destino / "custo_pulados.csv", index=False)
    return res, pd.DataFrame(pulados)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--modelos", nargs="*", default=None)
    p.add_argument("--repeticoes", type=int, default=REPETICOES)
    a = p.parse_args()
    res, pulados = rodar(modelos=a.modelos, repeticoes=a.repeticoes)
    if not pulados.empty:
        print("nao medidos: %s" % ", ".join(pulados["modelo"]))
    print(res.to_string(index=False) if not res.empty else "nada medido")


if __name__ == "__main__":
    main()
