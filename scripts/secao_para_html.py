# -*- coding: utf-8 -*-
"""Converte uma secao do relatorio em HTML legivel, para ler fora do editor.

Nao e um conversor de markdown geral, e nem tenta ser: cobre o que as minhas
secoes usam, que e titulo, paragrafo, lista, tabela, citacao, figura,
negrito e codigo.
Um conversor completo seria dependencia nova no projeto para resolver um
problema que tem seis construcoes.

A lacuna «falta: o que ← arquivo» ganha marcacao propria de proposito. Lida no
navegador, uma secao em esqueleto tem que mostrar os buracos, senao o HTML
parece pronto e a lacuna passa despercebida ate a entrega.

  python scripts/secao_para_html.py docs/final/secoes/4-1-desempenho.md saida.html
"""

import html
import io
import os
import re
import sys
from pathlib import Path

LACUNA = re.compile(r"«falta:\s*([^←»]+?)\s*(?:←\s*([^»]+?))?\s*»")
NEGRITO = re.compile(r"\*\*(.+?)\*\*")
CODIGO = re.compile(r"`([^`]+)`")
ITALICO = re.compile(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])")
LISTA = re.compile(r"^(\s*)[-*]\s+(.*)$")
NUMERADA = re.compile(r"^(\s*)\d+\.\s+(.*)$")
FIGURA = re.compile(r"^!\[(.*)\]\(([^)]+)\)\s*$")

ESTILO = """
:root {
  --fundo: #fbfaf7; --papel: #ffffff; --texto: #1d1c1a; --suave: #5c5a55;
  --linha: #e2ded5; --destaque: #7a4b16; --marca: #fdf3e0; --marca-linha: #e0b870;
  --codigo-fundo: #f1eee8;
}
:root:not([data-theme="light"]) { }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --fundo: #15140f; --papel: #1c1b16; --texto: #ebe7dc; --suave: #a09a8b;
    --linha: #34322a; --destaque: #e0a85c; --marca: #2a2316; --marca-linha: #6b541f;
    --codigo-fundo: #262319;
  }
}
:root[data-theme="dark"] {
  --fundo: #15140f; --papel: #1c1b16; --texto: #ebe7dc; --suave: #a09a8b;
  --linha: #34322a; --destaque: #e0a85c; --marca: #2a2316; --marca-linha: #6b541f;
  --codigo-fundo: #262319;
}
* { box-sizing: border-box; }
figure { margin: 2rem 0; }
figure img {
  display: block; width: 100%; height: auto;
  border: 1px solid var(--linha); border-radius: 4px; background: var(--papel);
}
figcaption {
  margin-top: 0.6rem; color: var(--suave);
  font-size: 0.92rem; line-height: 1.5;
}
body {
  margin: 0; background: var(--fundo); color: var(--texto);
  font: 17px/1.68 Georgia, "Iowan Old Style", "Times New Roman", serif;
  -webkit-text-size-adjust: 100%;
}
main { max-width: 46rem; margin: 0 auto; padding: 3.5rem 16px 6rem; }
h1 {
  font-size: 1.95rem; line-height: 1.22; margin: 0 0 1.6rem;
  letter-spacing: -0.01em;
}
h2 {
  font-size: 1.32rem; margin: 3rem 0 1rem; padding-top: 1.4rem;
  border-top: 1px solid var(--linha); letter-spacing: -0.005em;
}
h3 { font-size: 1.08rem; margin: 2.1rem 0 .7rem; color: var(--destaque); }
p { margin: 0 0 1.05rem; }
ul, ol { margin: 0 0 1.05rem; padding-left: 1.4rem; }
li { margin-bottom: .5rem; }
strong { font-weight: 700; }
blockquote {
  margin: 0 0 1.6rem; padding: .85rem 1.1rem; background: var(--papel);
  border-left: 3px solid var(--destaque); border-radius: 0 4px 4px 0;
  font-family: ui-sans-serif, system-ui, "Segoe UI", sans-serif;
  font-size: .88rem; line-height: 1.55; color: var(--suave);
}
blockquote p { margin: 0 0 .4rem; }
blockquote p:last-child { margin-bottom: 0; }
code {
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  font-size: .85em; background: var(--codigo-fundo); padding: .12em .38em;
  border-radius: 3px;
}
.tabela { overflow-x: auto; margin: 0 0 1.6rem; }
table {
  border-collapse: collapse; width: 100%;
  font-family: ui-sans-serif, system-ui, "Segoe UI", sans-serif;
  font-size: .88rem; line-height: 1.5;
}
th, td {
  text-align: left; padding: .55rem .7rem; border-bottom: 1px solid var(--linha);
  vertical-align: top;
}
th { font-weight: 600; color: var(--suave); white-space: nowrap; }
tbody tr:last-child td { border-bottom: none; }
.lacuna {
  display: block; margin: 0 0 1.05rem; padding: .6rem .85rem;
  background: var(--marca); border: 1px dashed var(--marca-linha);
  border-radius: 5px;
  font-family: ui-sans-serif, system-ui, "Segoe UI", sans-serif;
  font-size: .85rem; line-height: 1.5; color: var(--texto);
}
.lacuna b { color: var(--destaque); }
.lacuna .de { color: var(--suave); }
hr { border: none; border-top: 1px solid var(--linha); margin: 2.4rem 0; }
@media (max-width: 640px) {
  body { font-size: 16px; }
  main { padding: 2.2rem 16px 4rem; }
  h1 { font-size: 1.6rem; }
}
"""


def em_linha(t):
    """Negrito, codigo e lacuna dentro de um pedaco de texto ja escapado."""
    t = CODIGO.sub(lambda m: "<code>%s</code>" % m.group(1), t)
    t = NEGRITO.sub(lambda m: "<strong>%s</strong>" % m.group(1), t)
    t = ITALICO.sub(lambda m: "<em>%s</em>" % m.group(1), t)
    return t


def escapar(t):
    return html.escape(t, quote=False)


def lacuna_para_html(m):
    o_que, fonte = m.group(1), (m.group(2) or "").strip()
    saida = '<span class="lacuna"><b>falta</b> %s' % em_linha(escapar(o_que))
    if fonte:
        saida += '<br><span class="de">vem de %s</span>' % em_linha(escapar(fonte))
    return saida + "</span>"


# codigo vem antes de lacuna na alternancia, e a ordem e o ponto: a ficha de
# cada secao cita o exemplo da convencao entre crases, e sem esta precedencia o
# exemplo virava uma lacuna de verdade, cortando a frase que o explicava
TOKENS = re.compile(r"(?P<cod>`[^`]+`)|(?P<lac>«falta:[^»]*»)")


def linha(t):
    """Uma linha de texto comum. Dentro de crase nada e interpretado."""
    partes, fim = [], 0
    for m in TOKENS.finditer(t):
        partes.append(em_linha(escapar(t[fim:m.start()])))
        if m.group("cod"):
            partes.append("<code>%s</code>" % escapar(m.group("cod")[1:-1]))
        else:
            partes.append(lacuna_para_html(LACUNA.match(m.group("lac"))))
        fim = m.end()
    partes.append(em_linha(escapar(t[fim:])))
    return "".join(partes)


def celulas(l):
    return [c.strip() for c in l.strip().strip("|").split("|")]


# Folha sobria: preto no branco e Arial em tudo, para quem vai imprimir ou
# ler o relatorio fechado. Entra depois do estilo normal, so com --sobrio.
SOBRIO = """
:root, :root[data-theme="dark"], :root:not([data-theme="light"]) {
  --fundo: #ffffff; --papel: #ffffff; --texto: #000000; --suave: #000000;
  --linha: #9a9a9a; --destaque: #000000; --marca: #ffffff; --marca-linha: #9a9a9a;
  --codigo-fundo: #f2f2f2;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --fundo: #ffffff; --papel: #ffffff; --texto: #000000; --suave: #000000;
    --linha: #9a9a9a; --destaque: #000000; --marca: #ffffff; --marca-linha: #9a9a9a;
    --codigo-fundo: #f2f2f2;
  }
}
body, h1, h2, h3, figcaption, table, th, td, .nota {
  font-family: Arial, Helvetica, sans-serif;
}
body { font-size: 15px; line-height: 1.55; }
h1, h2, h3 { color: #000000; }
code, pre { font-family: "Courier New", monospace; }
"""


def converter(texto, mover=None):
    linhas = texto.replace("\r\n", "\n").split("\n")
    saida, i = [], 0
    titulo = None
    while i < len(linhas):
        l = linhas[i]
        crua = l.rstrip()

        if not crua.strip():
            i += 1
            continue

        if crua.startswith("# "):
            titulo = titulo or crua[2:].strip()
            saida.append("<h1>%s</h1>" % linha(crua[2:].strip()))
            i += 1
            continue
        if crua.startswith("### "):
            saida.append("<h3>%s</h3>" % linha(crua[4:].strip()))
            i += 1
            continue
        if crua.startswith("## "):
            saida.append("<h2>%s</h2>" % linha(crua[3:].strip()))
            i += 1
            continue
        if crua.strip() in ("---", "***", "___"):
            saida.append("<hr>")
            i += 1
            continue

        fig = FIGURA.match(crua.strip())
        if fig:
            legenda, caminho = fig.group(1).strip(), fig.group(2).strip()
            destino = mover(caminho) if mover else caminho
            peca = ['<figure><img src="%s" alt="%s">'
                    % (html.escape(destino, quote=True),
                       html.escape(legenda, quote=True))]
            if legenda:
                peca.append("<figcaption>%s</figcaption>" % linha(legenda))
            peca.append("</figure>")
            saida.append("".join(peca))
            i += 1
            continue

        if crua.startswith(">"):
            # uma linha ">" vazia separa paragrafos dentro da citacao. Sem isso
            # o cabecalho da secao sai colado, "paginas de Conceitos Nada aqui
            # depende", e o bloco que deveria ser a ficha da secao vira frase
            paragrafos, atual = [], []
            while i < len(linhas) and linhas[i].startswith(">"):
                corpo = linhas[i].lstrip(">").strip()
                if corpo:
                    atual.append(corpo)
                elif atual:
                    paragrafos.append(" ".join(atual))
                    atual = []
                i += 1
            if atual:
                paragrafos.append(" ".join(atual))
            saida.append("<blockquote>%s</blockquote>"
                         % "".join("<p>%s</p>" % linha(p) for p in paragrafos))
            continue

        # tabela: cabecalho, separador de tracos, corpo
        if crua.lstrip().startswith("|") and i + 1 < len(linhas) \
                and set(linhas[i + 1].replace("|", "").replace(" ", "")) <= set("-:") \
                and linhas[i + 1].strip():
            cab = celulas(crua)
            i += 2
            corpo = []
            while i < len(linhas) and linhas[i].lstrip().startswith("|"):
                corpo.append(celulas(linhas[i]))
                i += 1
            t = ["<div class=\"tabela\"><table><thead><tr>"]
            t += ["<th>%s</th>" % linha(c) for c in cab]
            t.append("</tr></thead><tbody>")
            for l2 in corpo:
                t.append("<tr>" + "".join("<td>%s</td>" % linha(c) for c in l2) + "</tr>")
            t.append("</tbody></table></div>")
            saida.append("".join(t))
            continue

        marca = LISTA.match(crua) or NUMERADA.match(crua)
        if marca:
            ordenada = bool(NUMERADA.match(crua))
            itens = []
            while i < len(linhas):
                m = NUMERADA.match(linhas[i]) if ordenada else LISTA.match(linhas[i])
                if not m:
                    break
                corpo = [m.group(2)]
                i += 1
                # continuacao indentada do mesmo item
                while i < len(linhas) and linhas[i].startswith("  ") \
                        and linhas[i].strip() \
                        and not LISTA.match(linhas[i]) and not NUMERADA.match(linhas[i]):
                    corpo.append(linhas[i].strip())
                    i += 1
                itens.append(" ".join(corpo))
            tag = "ol" if ordenada else "ul"
            saida.append("<%s>%s</%s>"
                         % (tag, "".join("<li>%s</li>" % linha(x) for x in itens), tag))
            continue

        bloco = []
        while i < len(linhas) and linhas[i].strip() \
                and not linhas[i].startswith(("#", ">", "|")) \
                and not FIGURA.match(linhas[i].strip()) \
                and not LISTA.match(linhas[i]) and not NUMERADA.match(linhas[i]):
            bloco.append(linhas[i].strip())
            i += 1
        saida.append("<p>%s</p>" % linha(" ".join(bloco)))

    return titulo or "Seção", "\n".join(saida)


MOLDE = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%(titulo)s</title>
<style>%(estilo)s</style>
</head>
<body>
<main>
%(corpo)s
</main>
</body>
</html>
"""


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__.strip().splitlines()[-1].strip())
    argumentos = [a for a in sys.argv[1:] if not a.startswith("--")]
    sobrio = "--sobrio" in sys.argv
    origem, destino = Path(argumentos[0]), Path(argumentos[1])
    # o caminho da figura no markdown e relativo a pasta da secao, e o HTML
    # pode sair em outra pasta. Sem reescrever, a imagem quebra em silencio
    def mover(caminho):
        if "://" in caminho:
            return caminho
        absoluto = (origem.parent / caminho).resolve()
        try:
            relativo = os.path.relpath(absoluto, destino.parent.resolve())
        except ValueError:
            return caminho
        return relativo.replace(os.sep, "/")

    titulo, corpo = converter(io.open(origem, encoding="utf-8").read(), mover)
    estilo = ESTILO + SOBRIO if sobrio else ESTILO
    pagina = MOLDE % {"titulo": html.escape(titulo), "estilo": estilo, "corpo": corpo}
    io.open(destino, "w", encoding="utf-8").write(pagina)
    print("%s -> %s  (%d caracteres, %d lacunas)"
          % (origem.name, destino, len(pagina),
             len(LACUNA.findall(io.open(origem, encoding="utf-8").read()))))


if __name__ == "__main__":
    main()
