# -*- coding: utf-8 -*-
"""Executa a avaliação final, retomando folds já terminados.

Exemplos:
  python src/executar_final.py --so logistica
  python src/executar_final.py --so naive_bayes
  python src/executar_final.py --jobs 1
  python src/executar_final.py --destino final_repeticao --refazer

O resultado médio só é publicado quando todos os dez folds de um modelo terminam.
"""
import argparse
import json
import platform
from pathlib import Path

import imblearn
import numpy as np
import pandas as pd
import sklearn

from e2 import base
from final import oficial, protocolo


def gravar_csv(caminho, linhas):
    if not linhas:
        return
    arquivo = caminho.with_suffix(".tmp")
    pd.DataFrame(linhas).to_csv(arquivo, index=False, encoding="utf-8")
    arquivo.replace(caminho)


def carregar_csv(caminho):
    return pd.read_csv(caminho).to_dict("records") if caminho.exists() else []


def gravar_json(caminho, conteudo):
    arquivo = caminho.with_suffix(".tmp")
    arquivo.write_text(json.dumps(conteudo, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    arquivo.replace(caminho)


def ambiente():
    return {
        "python": platform.python_version(),
        "sistema": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "imbalanced-learn": imblearn.__version__,
        "semente": base.SEMENTE,
        "alvo": "P75 do público do ano anterior",
        "externos": 10, "internos": 5, "metrica_busca": "roc_auc",
        "ordem_pipeline": ["ausentes", "encoding", "normalizacao",
                           "reducao", "balanceamento", "modelo"],
    }


def executar(nomes=None, destino=None, refazer=False, n_jobs=1):
    destino = Path(destino or oficial.SAIDA)
    destino.mkdir(parents=True, exist_ok=True)
    disponiveis = oficial.modulos()
    nomes = sorted(disponiveis) if nomes is None else list(nomes)
    desconhecidos = set(nomes) - set(disponiveis)
    if desconhecidos:
        raise ValueError("Modelos desconhecidos: %s" % sorted(desconhecidos))
    for nome in nomes:
        modulo = disponiveis[nome]
        if hasattr(modulo, "checar_grade"):
            modulo.checar_grade()
        if not all(hasattr(modulo, item)
                   for item in ("pipeline", "GRADE", "BUSCA", "JUSTIFICATIVA")):
            raise ValueError("Contrato incompleto no módulo %s" % nome)

    saidas = [
        "resultados_por_fold.csv", "resultados_folds.csv",
        "matrizes_confusao.csv", "roc_por_fold.csv", "hiperparametros.csv",
        "coeficientes_logistica.csv", "resultados.csv", "melhores.json",
        "ambiente.json", "folds.csv",
    ]
    if refazer:
        for nome in saidas:
            (destino / nome).unlink(missing_ok=True)

    X, y, _ = base.carregar_xy()
    pares = base.folds(n_splits=10, gravar=True, destino=destino)
    protocolo.checar_pares(pares, len(y))
    linhas = carregar_csv(destino / "resultados_por_fold.csv")
    matrizes = carregar_csv(destino / "matrizes_confusao.csv")
    rocs = carregar_csv(destino / "roc_por_fold.csv")
    hiper = carregar_csv(destino / "hiperparametros.csv")
    coeficientes = carregar_csv(destino / "coeficientes_logistica.csv")
    feitos = {(str(linha["modelo"]), int(linha["fold"])) for linha in linhas}
    if len(feitos) != len(linhas):
        raise ValueError("Folds duplicados; use --refazer")
    for nome, fold in feitos:
        if not any(m["modelo"] == nome and int(m["fold"]) == fold
                   for m in matrizes):
            raise ValueError("Matriz ausente no fold concluído; use --refazer")
        if not any(h["modelo"] == nome and int(h["fold"]) == fold
                   for h in hiper):
            raise ValueError("Hiperparâmetros ausentes; use --refazer")
        if not any(r["modelo"] == nome and int(r["fold"]) == fold
                   for r in rocs):
            raise ValueError("ROC ausente; use --refazer")

    for nome in nomes:
        for fold, (treino, teste) in enumerate(pares):
            if (nome, fold) in feitos:
                print("%s fold %d/10 já concluído" % (nome, fold + 1))
                continue
            print("%s fold %d/10: busca interna em 5 folds..." %
                  (nome, fold + 1), flush=True)
            resultado = protocolo.avaliar_fold(
                nome, disponiveis[nome], X, y, treino, teste, fold, n_jobs=n_jobs,
            )
            linhas.append(resultado["resultado"])
            matrizes.append(resultado["matriz"])
            rocs.extend(resultado["roc"])
            hiper.append(resultado["hiper"])
            coeficientes.extend(resultado["coeficientes"])
            # Salva os diagnósticos antes de marcar o fold como concluído.
            gravar_csv(destino / "matrizes_confusao.csv", matrizes)
            gravar_csv(destino / "roc_por_fold.csv", rocs)
            gravar_csv(destino / "hiperparametros.csv", hiper)
            gravar_csv(destino / "coeficientes_logistica.csv", coeficientes)
            gravar_csv(destino / "resultados_folds.csv", linhas)
            gravar_csv(destino / "resultados_por_fold.csv", linhas)
            feitos.add((nome, fold))
            print("  AUC %.4f  F1 %.4f" %
                  (resultado["resultado"]["roc_auc"],
                   resultado["resultado"]["f1"]), flush=True)
        resumo = protocolo.resumir(linhas)
        if not resumo.empty:
            gravar_csv(destino / "resultados.csv", resumo.to_dict("records"))
        gravar_json(destino / "melhores.json",
                   protocolo.melhores_por_frequencia(hiper))
        gravar_json(destino / "ambiente.json", ambiente())
    return protocolo.resumir(linhas)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--so", help="nome de um modelo, por exemplo logistica")
    parser.add_argument("--refazer", action="store_true")
    parser.add_argument("--destino", help="nome da pasta dentro de reports/")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    destino = (base.RAIZ / "reports" / args.destino
               if args.destino else oficial.SAIDA)
    resumo = executar([args.so] if args.so else None,
                      destino, args.refazer, args.jobs)
    print("Resumo dos modelos completos:")
    print(resumo.to_string(index=False)
          if not resumo.empty else "Nenhum modelo completo ainda")
    print("Arquivos em %s" % destino)


if __name__ == "__main__":
    main()
