# -*- coding: utf-8 -*-
"""Quanto a grade de reajuste limitou cada modelo, lido dos folds ja medidos.

O reajuste dentro da celula so cumpre o que promete se o otimo estiver DENTRO
da grade. Quando a busca escolhe a borda, o que a celula mede e onde a grade
acabou, e nao onde o modelo para de melhorar. Foi assim que a faixa curta do
naive bayes fabricou um efeito de escala de -0,1034 onde a deducao preve zero.

A coluna que importa e a assimetria entre as duas metades do fator escala. Uma
grade que satura por igual nos dois lados encurta os dois numeros e deixa a
diferenca entre eles quase intacta; uma que satura mais de um lado desloca a
diferenca, que e justamente o efeito que a secao 4.3 reporta.

Isto le o que a ablacao ja gravou e nao reajusta nada, entao e barato e pode
rodar depois da rodada longa. Os tres modelos sem grade de ablacao ficam de
fora: neles o hiperparametro esta congelado, que e uma limitacao maior e ja
anotada em separado.
"""

import json
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from final import ablacao  # noqa: E402

PASTA = RAIZ / "reports" / "final" / "analise"


def ler(pasta=PASTA):
    folds = pd.read_csv(pasta / "ablacao_folds.csv")
    celulas = pd.read_csv(pasta / "ablacao.csv")[["modelo", "rotulo", "escala"]]
    return folds.merge(celulas, on=["modelo", "rotulo"])


def tabela(folds, modulos=None):
    modulos = modulos or ablacao.modulos()
    linhas = []
    for nome in sorted(modulos):
        grade = getattr(modulos[nome], "GRADE_ABLACAO", None)
        if not grade:
            continue
        chave, valores = next(iter(grade.items()))
        sub = folds[folds["modelo"] == nome].copy()
        escolha = sub["reajuste"].map(lambda s: json.loads(s)[chave])
        for borda, valor in (("menor", min(valores)), ("maior", max(valores))):
            na_borda = escolha == valor
            com = float(na_borda[sub["escala"]].mean())
            sem = float(na_borda[~sub["escala"]].mean())
            linhas.append({"modelo": nome, "hiperparametro": chave, "borda": borda,
                           "valor": valor, "pontos_da_grade": len(valores),
                           "fracao_na_borda": float(na_borda.mean()),
                           "fracao_com_escala": com, "fracao_sem_escala": sem,
                           "assimetria": com - sem})
    return pd.DataFrame(linhas)


def main():
    t = tabela(ler())
    t.to_csv(PASTA / "ablacao_saturacao.csv", index=False)
    print(t.round(3).to_string(index=False))
    print("\nA leitura e a assimetria: ela desloca a diferenca que a secao 4.3 reporta.")


if __name__ == "__main__":
    main()
