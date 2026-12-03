# -*- coding: utf-8 -*-
"""Converte o relatorio em markdown para DOCX em duas colunas, no formato do artigo modelo.

Uso: python scripts/relatorio_para_docx.py <origem.md> <destino.docx>

O PDF sai do proprio Word, abrindo o DOCX e exportando, para que os dois
arquivos tenham exatamente o mesmo layout.
"""
import io
import re
import sys
from pathlib import Path

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ORIGEM = None
DESTINO = None

FONTE = "Arial"
CORPO = Pt(9)
MIUDO = Pt(7.5)
PRETO = RGBColor(0, 0, 0)

LARGURA_COLUNA = Inches(3.2)


def pinta(run, tamanho=CORPO):
    run.font.name = FONTE
    run.font.size = tamanho
    run.font.color.rgb = PRETO
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONTE)


PEDACO = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)", re.S)


def escreve(par, texto, tamanho=CORPO):
    """Escreve texto com negrito, italico e monoespacado inline."""
    for p in PEDACO.split(texto):
        if not p:
            continue
        if p.startswith("**") and p.endswith("**"):
            r = par.add_run(p[2:-2])
            r.bold = True
        elif p.startswith("*") and p.endswith("*"):
            r = par.add_run(p[1:-1])
            r.italic = True
        elif p.startswith("`") and p.endswith("`"):
            r = par.add_run(p[1:-1])
        else:
            r = par.add_run(p)
        pinta(r, tamanho)


def paragrafo(doc, texto, tamanho=CORPO, alinhamento=WD_ALIGN_PARAGRAPH.JUSTIFY,
              recuo=Inches(0.2), antes=0, depois=0, italico=False, versalete=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.alignment = alinhamento
    pf.first_line_indent = recuo
    pf.space_before = Pt(antes)
    pf.space_after = Pt(depois)
    pf.line_spacing = 0.98
    escreve(p, texto, tamanho)
    for r in p.runs:
        if italico:
            r.italic = True
        if versalete:
            r.font.small_caps = True
    return p


def duas_colunas(secao, n=2, espaco=260):
    cols = secao._sectPr.xpath("./w:cols")[0]
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(espaco))
    cols.set(qn("w:equalWidth"), "1")
    for filho in list(cols):
        cols.remove(filho)


def bordas(tabela):
    tbl = tabela._tbl
    pr = tbl.tblPr
    for marca in pr.findall(qn("w:tblLayout")):
        pr.remove(marca)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "autofit")
    pr.append(layout)
    for marca in pr.findall(qn("w:tblW")):
        pr.remove(marca)
    larg = OxmlElement("w:tblW")
    larg.set(qn("w:w"), "0")
    larg.set(qn("w:type"), "auto")
    pr.append(larg)
    marcas = OxmlElement("w:tblBorders")
    for lado in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement("w:" + lado)
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:color"), "000000")
        marcas.append(e)
    pr.append(marcas)


def monta():
    linhas = io.open(ORIGEM, encoding="utf-8").read().split("\n")
    doc = docx.Document()

    normal = doc.styles["Normal"]
    normal.font.name = FONTE
    normal.font.size = CORPO
    normal.font.color.rgb = PRETO

    s = doc.sections[0]
    s.page_width = Inches(8.5)
    s.page_height = Inches(11)
    s.left_margin = Inches(0.68)
    s.right_margin = Inches(0.68)
    s.top_margin = Inches(0.71)
    s.bottom_margin = Inches(0.97)

    i = 0
    n = len(linhas)
    legenda_pendente = None
    primeira_secao_feita = False

    while i < n:
        linha = linhas[i]
        bruto = linha.strip()

        if not bruto:
            i += 1
            continue

        # titulo e bloco de autoria, em uma coluna so
        if bruto.startswith("# "):
            paragrafo(doc, bruto[2:], Pt(18), WD_ALIGN_PARAGRAPH.CENTER, None, 0, 10)
            i += 1
            continue

        # cabecalho de secao
        if bruto.startswith("## "):
            if not primeira_secao_feita:
                # tudo que vem antes do primeiro "##" e cabecalho de uma coluna
                nova = doc.add_section(WD_SECTION.CONTINUOUS)
                nova.page_width = Inches(8.5)
                nova.page_height = Inches(11)
                nova.left_margin = Inches(0.68)
                nova.right_margin = Inches(0.68)
                nova.top_margin = Inches(0.71)
                nova.bottom_margin = Inches(0.97)
                duas_colunas(nova)
                primeira_secao_feita = True
            paragrafo(doc, bruto[3:], CORPO, WD_ALIGN_PARAGRAPH.CENTER, None,
                      10, 4, versalete=True)
            i += 1
            continue

        if bruto.startswith("### "):
            paragrafo(doc, bruto[4:], CORPO, WD_ALIGN_PARAGRAPH.LEFT, None,
                      8, 3, italico=True)
            i += 1
            continue

        # figura
        if bruto.startswith("!["):
            m = re.match(r"^!\[(.*)\]\((.*)\)$", bruto)
            legenda, caminho = m.group(1), m.group(2)
            arquivo = (Path(ORIGEM).parent / caminho).resolve()
            p = doc.add_paragraph()
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            p.add_run().add_picture(str(arquivo), width=LARGURA_COLUNA)
            paragrafo(doc, legenda, MIUDO, WD_ALIGN_PARAGRAPH.JUSTIFY, None, 0, 8)
            i += 1
            continue

        # tabela
        if bruto.startswith("|"):
            bloco = []
            while i < n and linhas[i].strip().startswith("|"):
                bloco.append(linhas[i].strip())
                i += 1
            celulas = [[c.strip() for c in l.strip("|").split("|")] for l in bloco]
            celulas = [c for c in celulas if not all(set(x) <= set("-: ") for x in c)]
            if legenda_pendente:
                paragrafo(doc, legenda_pendente, MIUDO, WD_ALIGN_PARAGRAPH.CENTER,
                          None, 8, 3)
                legenda_pendente = None
            colunas = len(celulas[0])
            corpo_tab = MIUDO if colunas <= 5 else Pt(MIUDO.pt - (1 if colunas <= 6 else 1.5))
            t = doc.add_table(rows=0, cols=colunas)
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            t.autofit = True
            bordas(t)
            for k, fila in enumerate(celulas):
                cl = t.add_row().cells
                for j, valor in enumerate(fila[:len(celulas[0])]):
                    cl[j].text = ""
                    p = cl[j].paragraphs[0]
                    p.paragraph_format.space_before = Pt(1)
                    p.paragraph_format.space_after = Pt(1)
                    escreve(p, valor, corpo_tab)
                    if k == 0:
                        for r in p.runs:
                            r.bold = True
                    ppr = p._p.get_or_add_pPr()
                    kin = OxmlElement("w:suppressAutoHyphens")
                    ppr.append(kin)
            paragrafo(doc, "", MIUDO, WD_ALIGN_PARAGRAPH.LEFT, None, 0, 6)
            continue

        # paragrafo: junta ate a linha em branco
        bloco = []
        while i < n and linhas[i].strip() and not linhas[i].strip().startswith(("#", "|", "![")):
            bloco.append(linhas[i].strip())
            i += 1
        texto = " ".join(bloco)

        # legenda de tabela: paragrafo so de negrito comecando por "Tabela"
        if re.match(r"^\*\*Tabela [IVXL]+ .*\*\*$", texto):
            legenda_pendente = texto
            continue

        # bloco de autoria, antes do primeiro cabecalho de secao
        if not primeira_secao_feita:
            paragrafo(doc, texto, CORPO, WD_ALIGN_PARAGRAPH.CENTER, None, 0, 4)
            continue

        # referencia numerada
        if re.match(r"^\[\d+\] ", texto):
            paragrafo(doc, texto, MIUDO, WD_ALIGN_PARAGRAPH.JUSTIFY,
                      Inches(-0.18), 0, 2)
            p = doc.paragraphs[-1]
            p.paragraph_format.left_indent = Inches(0.18)
            continue

        paragrafo(doc, texto, CORPO, WD_ALIGN_PARAGRAPH.JUSTIFY, Inches(0.2), 0, 2)

    doc.save(DESTINO)
    print("ok: %s" % DESTINO)


if __name__ == "__main__":
    ORIGEM = Path(sys.argv[1]).resolve()
    DESTINO = Path(sys.argv[2]).resolve()
    monta()
