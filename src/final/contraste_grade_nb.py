# -*- coding: utf-8 -*-
"""A prova de que o reajuste do naive bayes precisa de faixa propria.

O numero final da ablacao nao mostra sozinho que o reajuste era necessario: uma
faixa curta demais produz uma tabela que parece certa e credita a escala um
efeito que e da grade. Este contraste mede as 16 celulas duas vezes, com a faixa
da busca oficial e com a faixa larga, e guarda as duas leituras lado a lado.

A conferencia e o efeito de escala com o PCA DESLIGADO, e nao o efeito principal
do cubo. Um classificador que estima media e variancia por coluna nao muda de
fronteira quando a coluna e reescalada, entao ali a deducao preve zero. Nas
celulas com PCA a padronizacao muda o resultado de verdade, porque decide quais
colunas dominam as componentes, e misturar as duas metades esconde a conferencia.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RAIZ / "src"))

from final import ablacao  # noqa: E402
from final.modelos import naive_bayes as nb  # noqa: E402

SAIDA = RAIZ / "reports" / "final" / "analise"

FAIXAS = {
    "oficial": nb.SUAVIZACOES,
    "ablacao": nb.SUAVIZACOES_ABLACAO,
}


def medir(faixa):
    """As 16 celulas do naive bayes com a faixa de reajuste dada.

    Os CSV de cada passagem vao para uma pasta temporaria: o que esta analise
    entrega e o contraste entre as duas, nao as duas tabelas soltas.
    """
    nb.GRADE_ABLACAO = {"modelo__var_smoothing": faixa}
    with tempfile.TemporaryDirectory() as temporaria:
        res, _ = ablacao.rodar(["naive_bayes"], destino=temporaria)
        folds = pd.read_csv(Path(temporaria) / "ablacao_folds.csv")
    return res, folds


def ler(res, folds, faixa):
    """Os tres recortes do efeito de escala, porque sao tres frases diferentes.

    Confundi-los troca o criterio de aceite da secao 4.3, entao os tres saem no
    mesmo arquivo em vez de um deles sair como "o" efeito de escala:

    vs_referencia  a celula de escala contra a referencia, um par de celulas so
    principal      a media das oito com escala menos a das oito sem, o cubo todo
    sem_pca        a media das quatro sem PCA, com escala, menos as quatro sem

    A conferencia e sem_pca. Um classificador que estima media e variancia por
    coluna nao muda de fronteira quando a coluna e reescalada, entao ali a
    deducao preve zero. O recorte principal nao serve de portao: ele carrega as
    oito celulas com PCA, onde padronizar muda o resultado de verdade porque
    decide quais colunas dominam as componentes.
    """
    ref = float(res[res["eh_referencia"]]["roc_auc_media"].iloc[0])
    escala = float(res[res["rotulo"] == "escala"]["roc_auc_media"].iloc[0])
    sem_pca = res[~res["selecao"]]
    com = sem_pca[sem_pca["escala"]]["roc_auc_media"].mean()
    sem = sem_pca[~sem_pca["escala"]]["roc_auc_media"].mean()
    principal = (res[res["escala"]]["roc_auc_media"].mean()
                 - res[~res["escala"]]["roc_auc_media"].mean())
    rotulos = set(sem_pca["rotulo"])
    escolhas = folds[folds["rotulo"].isin(rotulos)]["reajuste"]
    topo = json.dumps({"modelo__var_smoothing": max(faixa)},
                      sort_keys=True, default=str)
    return {"faixa_menor": min(faixa), "faixa_maior": max(faixa),
            "fracao_no_topo_sem_pca": float((escolhas == topo).mean()),
            "pontos": len(faixa),
            "efeito_escala_sem_pca": float(com - sem),
            "efeito_escala_principal": float(principal),
            "efeito_escala_vs_referencia": escala - ref,
            "auc_referencia": ref,
            "auc_celula_escala": escala}


def main():
    original = nb.GRADE_ABLACAO
    linhas = []
    try:
        for nome, faixa in FAIXAS.items():
            res, folds = medir(faixa)
            linhas.append({"faixa": nome, **ler(res, folds, faixa)})
    finally:
        nb.GRADE_ABLACAO = original

    tabela = pd.DataFrame(linhas)
    SAIDA.mkdir(parents=True, exist_ok=True)
    tabela.to_csv(SAIDA / "ablacao_nb_contraste_de_grade.csv", index=False)
    print(tabela.to_string(index=False))
    print("\nA conferencia e efeito_escala_sem_pca, que a deducao preve em zero.")


if __name__ == "__main__":
    main()
