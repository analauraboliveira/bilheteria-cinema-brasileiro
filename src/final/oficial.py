# -*- coding: utf-8 -*-
"""O que a execucao oficial deixa gravado, lido do mesmo jeito por quem vem depois.

A robustez e a interpretabilidade nao ajustam hiperparametro: usam o que a busca
aninhada escolheu, nos mesmos folds. Tres arquivos de reports/final fazem essa
ponte, e este modulo e o unico que os le:

  folds.csv      o fold externo de cada filme, colunas indice e fold
  melhores.json  o hiperparametro escolhido de cada modelo, uma chave por modulo
                 de final.modelos, no formato do set_params do pipeline:
                 {"arvore": {"modelo__max_depth": 5, ...}, "knn": {...}}

O mesmo melhores.json e lido pela ablacao e pelo custo. Um modelo que nao esta
nele nao e avaliado aqui e aparece como pulado, para que uma execucao parcial
nunca seja lida como resultado.
"""

import importlib
import json
import pkgutil

import numpy as np
import pandas as pd

from e2 import base
from e2.espaco import ETAPAS, opcoes

SAIDA = base.RAIZ / "reports" / "final"
FOLDS = SAIDA / "folds.csv"
MELHORES = SAIDA / "melhores.json"


class FaltaArquivo(FileNotFoundError):
    """Um arquivo da execucao oficial ainda nao existe."""


def exigir(caminho):
    if not caminho.exists():
        nome = (caminho.relative_to(base.RAIZ).as_posix()
                if caminho.is_relative_to(base.RAIZ) else str(caminho))
        raise FaltaArquivo("falta %s; ele e gravado pela execucao oficial, "
                           "python src/executar_final.py" % nome)
    return caminho


def modulos():
    """Os modulos de modelo, descobertos no pacote em vez de listados."""
    import final.modelos as pacote
    return {info.name: importlib.import_module("final.modelos.%s" % info.name)
            for info in pkgutil.iter_modules(pacote.__path__)}


def folds(caminho=FOLDS, n_filmes=None):
    """Os pares treino e teste da particao oficial, na ordem dos folds.

    Le o arquivo em vez de refazer o StratifiedKFold: se a execucao oficial
    mudar a particao, quem usa os folds acompanha, em vez de avaliar em outra.
    """
    tabela = pd.read_csv(exigir(caminho)).sort_values("indice")
    indices = tabela["indice"].to_numpy()
    if not np.array_equal(indices, np.arange(len(tabela))):
        raise ValueError("folds.csv nao cobre os filmes de 0 a n-1 uma vez cada")
    if n_filmes is not None and len(tabela) != n_filmes:
        raise ValueError("folds.csv tem %d filmes, a base tem %d" % (len(tabela), n_filmes))
    fold = tabela["fold"].to_numpy()
    return [(np.flatnonzero(fold != f), np.flatnonzero(fold == f))
            for f in sorted(np.unique(fold))]


def melhores(caminho=MELHORES):
    """O dicionario modelo -> hiperparametros escolhidos."""
    return json.loads(exigir(caminho).read_text(encoding="utf-8"))


def _valor(chave, valor):
    """Desfaz o que o JSON perde: tupla vira lista, objeto vira texto.

    A etapa inteira entra na busca quando o que varia e o balanceamento; no JSON
    ela chega como o id da opcao ou como o repr do objeto, e aqui volta a ser um
    objeto novo da mesma opcao.
    """
    if chave in ETAPAS and isinstance(valor, str):
        disponiveis = opcoes(chave)
        if valor in disponiveis:
            return disponiveis[valor]()
        if valor == "passthrough":
            return valor
        for fabrica in disponiveis.values():
            objeto = fabrica()
            if repr(objeto) == valor:
                return objeto
        raise ValueError("opcao desconhecida para a etapa %s: %s" % (chave, valor))
    if isinstance(valor, list):
        return tuple(valor)
    return valor


def pipeline_ajustado(modulo, params):
    """O pipeline do modulo com o hiperparametro escolhido, ainda sem ajuste."""
    p = modulo.pipeline()
    if params:
        p.set_params(**{k: _valor(k, v) for k, v in params.items()})
    return p


def selecionados(nomes=None, caminho=MELHORES):
    """Os pipelines ajustaveis de cada modelo com hiperparametro gravado.

    Devolve o dicionario nome -> pipeline e a lista dos pulados, com o motivo.
    """
    escolhidos = melhores(caminho)
    disponiveis = modulos()
    pipelines, pulados = {}, []
    for nome in nomes or sorted(set(disponiveis) | set(escolhidos)):
        if nome not in disponiveis:
            pulados.append({"modelo": nome, "motivo": "modulo ausente"})
        elif nome not in escolhidos:
            pulados.append({"modelo": nome, "motivo": "sem hiperparametro em melhores.json"})
        else:
            pipelines[nome] = pipeline_ajustado(disponiveis[nome], escolhidos[nome])
    return pipelines, pulados
