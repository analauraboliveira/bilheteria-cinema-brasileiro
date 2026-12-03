# -*- coding: utf-8 -*-
"""Monta o relatório final com as seções de cada pessoa, sem inventar números.

Uso: python src/montar_relatorio_final.py [--docx]
A opção --docx exige pandoc instalado no computador.
"""
import argparse
import re
import shutil
import subprocess
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
SECOES = RAIZ / "docs" / "final" / "secoes"
SAIDA = RAIZ / "docs" / "final" / "relatorio-final.md"

ORDEM = [
    "1-introducao", "conceitos-logistica-naive-bayes",
    "conceitos-knn-mlp-preprocessamento", "conceitos-arvores-ensembles",
    "3-1-base-de-dados", "3-2-protocolo-experimental", "4-1-desempenho",
    "4-2-visualizacoes-robustez", "4-3-efeito-do-preprocessamento",
    "4-4-analise-dos-resultados", "5-conclusoes",
]

CABECALHO = """# Modelos de classificação para o sucesso de bilheteria do cinema brasileiro

**Projeto final — CIN0144 · Grupo 11**
Ana Laura, Ana Raquel e Laura Virginia

---
"""


def montar():
    partes = [CABECALHO]
    for nome in ORDEM:
        arquivo = SECOES / (nome + ".md")
        if not arquivo.exists():
            partes.append("<!-- Seção ainda não entregue: %s -->" % nome)
            continue
        texto = arquivo.read_text(encoding="utf-8")
        texto = "\n".join(
            linha for linha in texto.splitlines()
            if not linha.lstrip().startswith("> Dona:")
        )
        texto = texto.replace("](../../../reports/", "](../../reports/")
        partes.append(texto.strip())
    partes.append("# Referências")
    for pessoa in (1, 2, 3):
        arquivo = RAIZ / "docs" / "final" / (
            "referencias-pessoa-%d.md" % pessoa)
        if not arquivo.exists():
            continue
        texto = arquivo.read_text(encoding="utf-8")
        texto = re.sub(r"(?m)^#{1,3} Referências.*\n", "", texto)
        partes.append(texto.strip())
    return "\n\n".join(partes).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--docx", action="store_true")
    args = parser.parse_args()
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(montar(), encoding="utf-8")
    print("Gravado:", SAIDA.relative_to(RAIZ))
    if args.docx:
        if not shutil.which("pandoc"):
            raise SystemExit("pandoc não está instalado; Markdown gerado")
        caminho = SAIDA.with_suffix(".docx")
        comando = ["pandoc", str(SAIDA), "-o", str(caminho)]
        modelo = RAIZ / "docs" / "e2" / "estilo-relatorio.docx"
        if modelo.exists():
            comando.extend(["--reference-doc", str(modelo)])
        subprocess.run(comando, check=True)
        print("Gravado:", caminho.relative_to(RAIZ))


if __name__ == "__main__":
    main()
