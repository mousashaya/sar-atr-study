"""
Convert paper2_ships.md to an IEEE two-column LaTeX file (IEEEtran journal) and build the PDF with tectonic.
Adapted from build_paper1_tex.py (2026-12-21): paper 2 uses "- [Key] text" references, free-form [Key; Key] citations
and single-line ![caption](path) figures.

Handles: title/abstract, numbered sections (arabic, to match "Section 4.2" in the text), pipe tables -> tabular
(wide ones span both columns), figures, [Author Year] citations -> \\cite in order of first use, and the reference list.

Output: paper2_tex/paper2_ships.tex (+ figures copied), paper2_tex/paper2_ships.pdf
Usage: venv/bin/python scripts/build_paper2_tex.py
"""
import re
import shutil
import subprocess
from pathlib import Path

SRC = Path('paper2_ships.md')
OUT = Path('paper2_tex'); OUT.mkdir(exist_ok=True)
(OUT / 'figures').mkdir(exist_ok=True)
CITE = re.compile(r'\[((?:[A-Z][A-Za-z]+ \d{4})(?:; [A-Z][A-Za-z]+ \d{4})*)\]')


def pandoc(md, block=False):
    out = subprocess.run(['pandoc', '-f', 'markdown+raw_tex-implicit_figures', '-t', 'latex', '--wrap=none'],
                         input=md, capture_output=True, text=True, check=True).stdout.strip()
    return out


def cells_to_latex(cells):
    sep = '\n\nZZCELLSEPZZ\n\n'
    out = pandoc(sep.join(c if c.strip() else 'ZZEMPTYZZ' for c in cells)).replace('ZZEMPTYZZ', '')
    parts = [p.strip() for p in out.split('ZZCELLSEPZZ')]
    assert len(parts) == len(cells), (len(parts), len(cells))
    return [p.replace('\n', ' ') for p in parts]


def table_block(title, lines):
    rows = [[c.strip() for c in l.strip().strip('|').split('|')] for l in lines]
    head, body = rows[0], rows[2:]
    ncol = len(head)
    flat = cells_to_latex(head + [c for r in body for c in r] + [title])
    t_title = flat[-1]
    head_l = flat[:ncol]; body_l = [flat[ncol + i * ncol: ncol + (i + 1) * ncol] for i in range(len(body))]
    wide = ncol >= 5 or any(len(c) > 45 for r in rows for c in r) or sum(len(h) for h in head) > 60
    env = 'table*' if wide else 'table'
    first = 'p{3.2cm}' if wide and any(len(r[0]) > 18 for r in rows) else 'l'
    spec = first + 'c' * (ncol - 1)
    if any(len(c) > 60 for r in rows for c in r[1:]):
        w = (0.62 if first != "l" else 0.75) / (ncol - 1)
        spec = first + ''.join(f'>{{\\centering\\arraybackslash}}p{{{w:.2f}\\textwidth}}' for _ in range(ncol - 1))
    tex = [f'\\begin{{{env}}}[!t]', '\\centering', '\\footnotesize',
           f'\\parbox{{{"0.9\\textwidth" if wide else "\\columnwidth"}}}{{\\centering {t_title}}}\\\\[3pt]',
           '\\renewcommand{\\arraystretch}{1.15}', f'\\begin{{tabular}}{{{spec}}}', '\\hline',
           ' & '.join(f'\\textbf{{{h}}}' if h and '\\textbf' not in h else h for h in head_l) + ' \\\\', '\\hline']
    tex += [' & '.join(r) + ' \\\\' for r in body_l]
    tex += ['\\hline', '\\end{tabular}', f'\\end{{{env}}}']
    return '\n'.join(tex)


def main():
    md = SRC.read_text()
    title = re.search(r'^\*\*(Classifying[^*]+)\*\*$', md, re.M).group(1)
    md = md[md.index('## Abstract'):]
    md = md[:md.index('\n---\n**Sources for numbers')] if '**Sources for numbers' in md else md
    refs_md = md[md.index('## References'):]
    md = md[:md.index('## References')]

    refs = {m.group(1): m.group(2) for m in re.finditer(r'^- \[([^\]]+)\] (.+)$', refs_md, re.M)}
    keyname = {k: re.sub(r'\W', '', k).lower() for k in refs}
    cite = re.compile(r'\[([^\]\[]+)\](?!\()')
    order = []
    def sub(m):
        keys = m.group(1).split('; ')
        if not all(k in refs for k in keys): return m.group(0)
        for k in keys:
            if k not in order: order.append(k)
        return '\\cite{' + ','.join(keyname[k] for k in keys) + '}'
    md = cite.sub(sub, md)
    unused = [k for k in refs if k not in order]

    # figures: ![caption](path){width=...}
    def fig(m):
        cap, path = m.group(1), m.group(2)
        name = Path(path).name
        shutil.copy(path, OUT / 'figures' / name)
        return (f'\\begin{{figure*}}[!t]\n\\centering\n\\includegraphics[width=0.9\\textwidth]{{figures/{name}}}\n'
                f'\\caption{{{pandoc(cap)}}}\n\\end{{figure*}}')
    md = re.sub(r'^!\[(.+)\]\(([^)]+)\)(?:\{[^}]*\})?$', fig, md, flags=re.M)

    # tables: "**Table X.** caption" paragraph followed by a pipe table
    def tab(m):
        return table_block(m.group(1), m.group(2).strip('\n').split('\n'))
    md = re.sub(r'(\*\*(?:Supplementary )?Table [A-Z0-9]+\.\*\*[^\n]+)\n\n((?:\|[^\n]+\|\n)+)', tab, md)
    assert '\n|' not in md, 'unconverted table'

    # headings: strip manual numbers, demote
    md = re.sub(r'^## \d+\. (.+)$', r'## \1', md, flags=re.M)
    md = re.sub(r'^### \d+\.\d+ (.+)$', r'### \1', md, flags=re.M)
    md = md.replace('\n---\n', '\n')

    abstract = md[md.index('## Abstract') + len('## Abstract'):md.index('## Introduction')].strip()
    body = md[md.index('## Introduction'):]
    ack = ''
    if '## Acknowledgment' in body:
        ack = body[body.index('## Acknowledgment') + len('## Acknowledgment'):].strip()
        body = body[:body.index('## Acknowledgment')]
    body = body.replace('## Code and Data', '## Code and Data {-}')

    body_tex = subprocess.run(['pandoc', '-f', 'markdown+raw_tex-implicit_figures', '-t', 'latex', '--wrap=none',
                               '--top-level-division=section', '--shift-heading-level-by=-1'],
                              input=body, capture_output=True, text=True, check=True).stdout
    body_tex = re.sub(r'\\label\{[^}]*\}', '', body_tex)
    body_tex = body_tex.replace('\\tightlist', '')

    bib = '\n'.join(f'\\bibitem{{{keyname[k]}}} {pandoc(refs[k])}' for k in order)

    doc = rf"""\documentclass[journal]{{IEEEtran}}
\usepackage{{iftex}}
\ifXeTeX
  \usepackage{{fontspec}}
  \setmainfont{{texgyretermes}}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]
\else
  \usepackage[utf8]{{inputenc}}
  \usepackage[T1]{{fontenc}}
  \usepackage{{newtxtext}}
\fi
\usepackage{{graphicx,array,amsmath}}
\usepackage[hidelinks]{{hyperref}}
\renewcommand{{\thesection}}{{\arabic{{section}}}}
\renewcommand{{\thesubsection}}{{\thesection.\arabic{{subsection}}}}
\renewcommand{{\thesubsectiondis}}{{\thesubsection}}
\renewcommand{{\thesectiondis}}{{\thesection.}}
\providecommand{{\tightlist}}{{}}
\setlength{{\emergencystretch}}{{1.5em}}
\begin{{document}}
\title{{{pandoc(title)}}}
\author{{Mousa~Shaya%
\thanks{{M. Shaya is with Shaya Software and Systems LLC and with Arizona State University, Tempe, AZ, USA (e-mail: mshaya01.ml@gmail.com).}}}}
\maketitle
\begin{{abstract}}
{pandoc(abstract)}
\end{{abstract}}
\begin{{IEEEkeywords}}
Synthetic aperture radar, Sentinel-1, ship classification, AIS, dark vessels, domain shift, shortcut learning, evaluation.
\end{{IEEEkeywords}}

{body_tex}

\section*{{Acknowledgment}}
{pandoc(ack)}

\begin{{thebibliography}}{{99}}
{bib}
\end{{thebibliography}}
\end{{document}}
"""
    for u, t in {'±': r'\ensuremath{\pm}', '°': r'\ensuremath{^\circ}', '×': r'\ensuremath{\times}',
                 '→': r'\ensuremath{\rightarrow}', '−': r'\ensuremath{-}', '©': r'\textcopyright{}', 'è': r'\`{e}', '≤': r'\ensuremath{\le}', '≥': r'\ensuremath{\ge}', '≈': r'\ensuremath{\approx}'}.items():
        doc = doc.replace(u, t)
    bad = sorted({c for c in doc if ord(c) > 127})
    assert not bad, bad
    (OUT / 'paper2_ships.tex').write_text(doc)
    r = subprocess.run(['tectonic', '-X', 'compile', 'paper2_ships.tex'], cwd=OUT, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-3000:])
    print('unused references:', unused)


if __name__ == '__main__':
    main()
