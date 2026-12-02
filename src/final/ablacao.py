# -*- coding: utf-8 -*-
"""O efeito do pre-processamento nos oito modelos, com o hiperparametro ja ajustado.

A Entrega 2 mediu o pre-processamento com um modelo so, o kNN fixo em sete
vizinhos, e achou 0,122 de AUC entre a pior e a melhor combinacao. Fica em
aberto se esse numero diz algo sobre o pre-processamento ou sobre o kNN: ele e o
modelo que mais depende de escala, porque mede distancia, e e plausivel que uma
arvore nao sinta nada do mesmo efeito. Esta e a pergunta desta parte.

POR QUE FATORIAL COMPLETO, E NAO UMA ETAPA POR VEZ
Trocar uma etapa de cada vez e mais barato e responde menos. A Entrega 2 ja
mediu que as etapas conversam entre si: o PCA custa 0,065 de AUC quando nao ha
padronizacao antes, e 0,002 quando ha. Num desenho de uma etapa por vez esse
numero sai como um valor so, a media dos dois contextos, e a conversa entre as
duas etapas some do relatorio. Com quatro fatores binarios o cubo inteiro tem 16
celulas por modelo, custa quase o mesmo, e permite separar efeito principal de
interacao.

Cada fator e a tecnica aplicada contra a tecnica ausente. A selecao entra como
PCA, e nao como a melhor das duas, porque e no PCA que a interacao medida na
Entrega 2 mora: queremos saber se ela reaparece nos outros sete modelos ou se
era um fato sobre o kNN.

O VIES QUE ISTO TEM, E O QUE FAZEMOS COM ELE
O hiperparametro foi ajustado sob uma combinacao de pre-processamento so. Usa-lo
congelado nas outras celulas mistura duas coisas: quanto a tecnica atrapalha o
modelo, e quanto o hiperparametro estava casado com a tecnica que saiu. No kNN o
efeito e grosseiro: o melhor k sem padronizacao nao e o melhor k com, e manter o
k da referencia faz a falta de escala parecer pior do que e.

Onde da para corrigir, corrigimos: um modulo que declara GRADE_ABLACAO reajusta
dentro de cada celula, numa grade reduzida ao hiperparametro que conversa com os
fatores. Onde nao da, por custo, o numero sai congelado e a limitacao vai escrita
no relatorio, junto da direcao do vies. Isto nao e detalhe de implementacao: e a
diferenca entre "a padronizacao vale 0,039" e "a padronizacao vale ate 0,039".

O CONTRATO DE ENTRADA
Os hiperparametros ajustados vem de reports/final/melhores.json, que a execucao
oficial grava, no formato

  {"knn": {"modelo__n_neighbors": 7, "modelo__weights": "distance"}, "mlp": {...}}

uma chave por modulo de final.modelos, no formato do set_params do pipeline. Um
modelo ausente do arquivo e pulado e aparece no resumo como nao medido, para que
uma execucao parcial nunca seja confundida com um efeito nulo.
"""

import argparse
import importlib
import itertools
import json
import pkgutil
import time
import warnings
from pathlib import Path

import pandas as pd
from sklearn.metrics import get_scorer
from sklearn.model_selection import GridSearchCV

from e2 import base
from e2.espaco import opcoes

# fator -> etapa do pipeline, valor com a tecnica, valor sem ela. A imputacao
# fica fora: nao e escolha de modelagem, e condicao para o resto rodar
FATORES = {
    "escala": ("normalizacao", "padrao", "sem"),
    "encoding": ("encoding", "alvo", "onehot"),
    "selecao": ("reducao", "pca", "sem"),
    "balanceamento": ("balanceamento", "subamostragem", "sem"),
}

# a celula de referencia, com os quatro fatores desligados: imputar, one-hot e
# mais nada. E o mesmo baseline da Entrega 2, e e contra ele que todo ganho
# desta tabela e medido
DESLIGADO = {f: False for f in FATORES}

PRINCIPAL = "roc_auc"
METRICAS = [PRINCIPAL, "f1", "recall", "precision"]

SAIDA = base.RAIZ / "reports" / "final"
MELHORES = SAIDA / "melhores.json"


def modulos():
    """Os modulos de modelo, descobertos em vez de listados.

    Lista fixa daria divergencia silenciosa com os seis modelos das outras duas
    pessoas: quem adicionasse um modulo teria que lembrar de editar aqui.
    """
    import final.modelos as pacote
    return {info.name: importlib.import_module("final.modelos.%s" % info.name)
            for info in pkgutil.iter_modules(pacote.__path__)}


def config_de(modulo, niveis):
    """O pre-processamento de uma celula: a imputacao do modulo, os fatores ligados."""
    config = {"ausentes": modulo.PRE_PROCESSAMENTO["ausentes"]}
    for fator, (etapa, com, sem) in FATORES.items():
        config[etapa] = com if niveis[fator] else sem
    return config


def celulas(modulo):
    """As 16 celulas do cubo, da referencia ate os quatro fatores ligados."""
    nomes = list(FATORES)
    saida = []
    for combinacao in itertools.product([False, True], repeat=len(nomes)):
        niveis = dict(zip(nomes, combinacao))
        ligados = [f for f in nomes if niveis[f]]
        saida.append({
            "niveis": niveis,
            "rotulo": "+".join(ligados) if ligados else "referencia",
            "ligados": len(ligados),
            "config": config_de(modulo, niveis),
            "eh_referencia": niveis == DESLIGADO,
        })
    return sorted(saida, key=lambda c: (c["ligados"], c["rotulo"]))


def montar(modulo, config, params):
    """O pipeline do modulo com o pre-processamento trocado pelo da celula."""
    p = modulo.pipeline()
    for etapa, opcao in config.items():
        p.set_params(**{etapa: opcoes(etapa)[opcao]()})
    if params:
        p.set_params(**params)
    return p


def medir(modulo, celula, params, X, y, pares, interno=3):
    """A celula nos 10 folds, reajustando o hiperparametro quando o modulo deixa.

    O reajuste roda numa validacao interna do proprio fold de treino, nunca no
    fold de teste: medir e ajustar no mesmo conjunto inflaria toda celula por
    igual e a comparacao entre fatores perderia o sentido.
    """
    grade = getattr(modulo, "GRADE_ABLACAO", None)
    por_fold = []
    inicio = time.perf_counter()
    for i, (treino, teste) in enumerate(pares):
        p = montar(modulo, celula["config"], params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if grade:
                busca = GridSearchCV(p, grade, scoring=PRINCIPAL, cv=interno, n_jobs=-1)
                busca.fit(X.iloc[treino], y.iloc[treino])
                p, marcas = busca.best_estimator_, busca.best_params_
            else:
                p.fit(X.iloc[treino], y.iloc[treino])
                marcas = {}
            valores = {m: float(get_scorer(m)(p, X.iloc[teste], y.iloc[teste]))
                       for m in METRICAS}
        por_fold.append({"fold": i, **valores,
                         "reajuste": json.dumps(marcas, sort_keys=True, default=str)})
    return pd.DataFrame(por_fold), time.perf_counter() - inicio


def rodar(modelos=None, destino=SAIDA, melhores=MELHORES):
    """Todas as celulas de todos os modelos medidos, mais os efeitos e interacoes."""
    X, y, _ = base.carregar_xy()
    pares = base.folds(n_splits=10)
    ajustados = json.loads(melhores.read_text(encoding="utf-8")) if melhores.exists() else {}

    disponiveis = modulos()
    alvos = modelos or sorted(disponiveis)
    linhas, folds, pulados = [], [], []
    for nome in alvos:
        if nome not in disponiveis:
            pulados.append({"modelo": nome, "motivo": "modulo ausente"})
            continue
        if nome not in ajustados:
            pulados.append({"modelo": nome, "motivo": "sem hiperparametro em melhores.json"})
            continue
        modulo = disponiveis[nome]
        reajusta = hasattr(modulo, "GRADE_ABLACAO")
        for celula in celulas(modulo):
            tabela, tempo = medir(modulo, celula, ajustados[nome], X, y, pares)
            linha = {"modelo": nome, "rotulo": celula["rotulo"],
                     "eh_referencia": celula["eh_referencia"],
                     "ligados": celula["ligados"], "reajusta": reajusta,
                     "tempo_total_s": round(tempo, 2),
                     **{f: celula["niveis"][f] for f in FATORES}}
            for m in METRICAS:
                linha["%s_media" % m] = float(tabela[m].mean())
                linha["%s_dp" % m] = float(tabela[m].std(ddof=1))
            linhas.append(linha)
            folds.append(tabela.assign(modelo=nome, rotulo=celula["rotulo"]))
            print("  %-6s %-34s AUC %.4f +- %.4f  %6.1fs"
                  % (nome, celula["rotulo"], linha["roc_auc_media"],
                     linha["roc_auc_dp"], tempo))

    res = pd.DataFrame(linhas)
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    if not res.empty:
        res = com_ganho(res)
        res.to_csv(destino / "ablacao.csv", index=False)
        pd.concat(folds, ignore_index=True).to_csv(destino / "ablacao_folds.csv", index=False)
        efeitos_principais(res).to_csv(destino / "ablacao_efeitos.csv", index=False)
        interacoes(res).to_csv(destino / "ablacao_interacoes.csv", index=False)
        sensibilidade(res).to_csv(destino / "ablacao_sensibilidade.csv", index=False)
    if pulados:
        pd.DataFrame(pulados).to_csv(destino / "ablacao_pulados.csv", index=False)
    return res, pd.DataFrame(pulados)


def com_ganho(res):
    """Cada celula menos a referencia do mesmo modelo, para cada metrica."""
    ref = res[res["eh_referencia"]].set_index("modelo")
    for m in METRICAS:
        res["ganho_%s" % m] = res.apply(
            lambda linha: linha["%s_media" % m] - ref.loc[linha["modelo"], "%s_media" % m],
            axis=1)
    return res


def efeitos_principais(res, m=PRINCIPAL):
    """Quanto cada fator vale, em media, nas 8 celulas em que esta ligado.

    Num fatorial completo o efeito principal e a media das celulas com o fator
    ligado menos a media das celulas sem ele. Como as outras tres etapas variam
    igual nos dois lados, o que sobra e o fator, e nao o contexto.
    """
    if res.empty:
        return pd.DataFrame()
    linhas = []
    for modelo, sub in res.groupby("modelo"):
        for fator in FATORES:
            com = sub[sub[fator]][m + "_media"]
            sem = sub[~sub[fator]][m + "_media"]
            linhas.append({"modelo": modelo, "fator": fator,
                           "efeito": float(com.mean() - sem.mean()),
                           "com": float(com.mean()), "sem": float(sem.mean()),
                           "celulas": int(len(com)),
                           "reajusta": bool(sub["reajusta"].iloc[0])})
    return pd.DataFrame(linhas).sort_values(["modelo", "efeito"], ascending=[True, False])


def interacoes(res, m=PRINCIPAL):
    """O efeito de um fator com o outro ligado, e com o outro desligado.

    A diferenca entre os dois e a interacao. Foi assim que a Entrega 2 viu o PCA
    custar 0,065 sem escala e 0,002 com, e e isso que se procura nos outros sete
    modelos. Interacao perto de zero significa que os dois fatores nao conversam,
    e aí uma etapa por vez teria bastado.

    Os dois sentidos de cada par sao gerados, porque sao duas frases diferentes:
    "o PCA custa mais sem padronizacao" e "a padronizacao vale mais com PCA". O
    valor da interacao e o mesmo nos dois, o que serve de conferencia.
    """
    if res.empty:
        return pd.DataFrame()
    linhas = []
    for modelo, sub in res.groupby("modelo"):
        for a, b in itertools.permutations(FATORES, 2):
            efeitos = {}
            for estado in (False, True):
                recorte = sub[sub[b] == estado]
                efeitos[estado] = (recorte[recorte[a]][m + "_media"].mean()
                                   - recorte[~recorte[a]][m + "_media"].mean())
            linhas.append({"modelo": modelo, "fator": a, "condicionado_a": b,
                           "efeito_sem": float(efeitos[False]),
                           "efeito_com": float(efeitos[True]),
                           "interacao": float(efeitos[True] - efeitos[False])})
    tabela = pd.DataFrame(linhas)
    tabela["forte"] = tabela["interacao"].abs() > tabela[
        ["efeito_sem", "efeito_com"]].abs().max(axis=1) / 2
    return tabela.sort_values("interacao", key=abs, ascending=False)


def sensibilidade(res, m=PRINCIPAL):
    """Quanto cada modelo se move entre a pior e a melhor celula do cubo.

    A amplitude, e nao a media, porque o que esta em jogo e se trocar a tecnica
    muda o resultado do modelo; uma media de ganhos positivos e negativos esconde
    exatamente isso. E o numero comparavel com os 0,122 da Entrega 2.
    """
    if res.empty:
        return pd.DataFrame()
    linhas = []
    for modelo, sub in res.groupby("modelo"):
        g = sub["ganho_%s" % m]
        melhor = sub.loc[sub[m + "_media"].idxmax()]
        linhas.append({"modelo": modelo, "amplitude": float(g.max() - g.min()),
                       "pior": float(g.min()), "melhor": float(g.max()),
                       "melhor_celula": melhor["rotulo"],
                       "reajusta": bool(sub["reajusta"].iloc[0])})
    return pd.DataFrame(linhas).sort_values("amplitude", ascending=False)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--modelos", nargs="*", help="so estes; o padrao e todos")
    p.add_argument("--destino", default=str(SAIDA))
    args = p.parse_args()

    destino = Path(args.destino)
    print("ablacao: 16 celulas por modelo, quatro fatores binarios, 10 folds")
    res, pulados = rodar(args.modelos, destino=destino)
    if not pulados.empty:
        print("\nnao medidos:")
        for _, linha in pulados.iterrows():
            print("  %-6s %s" % (linha["modelo"], linha["motivo"]))
    if res.empty:
        return
    print("\n== EFEITO PRINCIPAL DE CADA FATOR ==")
    print(efeitos_principais(res).to_string(index=False))
    fortes = interacoes(res)
    fortes = fortes[fortes["forte"]]
    print("\n== INTERACOES QUE VALEM METADE DO EFEITO OU MAIS ==")
    print(fortes.to_string(index=False) if not fortes.empty
          else "Nenhuma. Uma etapa por vez teria bastado nestes modelos.")
    print("\n== SENSIBILIDADE AO PRE-PROCESSAMENTO ==")
    print(sensibilidade(res).to_string(index=False))
    print("\nNa Entrega 2, com o kNN fixo, a amplitude foi 0,122.")
    print("gravado em %s" % destino)


if __name__ == "__main__":
    main()
