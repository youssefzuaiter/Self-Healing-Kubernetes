"""Convert paper/DRAFT.md to paper/main.tex (article class, natbib via apacite).

Tailored to this draft: headings, paragraphs, bold/italic/code, flat and nested bullet
lists, one numbered list, blockquoted tables and figure captions, ref-marker citations.
ARS comment markers are stripped after the citations they carry are converted.

Reference list. apacite.bst follows APA 6 (it truncates author lists at seven, prints
"Retrieved from" and "doi:", and lowercases proceedings titles). So the PDF uses the audited
APA 7 list from DRAFT.md's References section instead, and takes only the citation labels
from apacite. Run from paper/:

  1. python3 -I tools/md2tex.py DRAFT.md main.tex            # BibTeX mode
  2. tectonic --keep-intermediates --outdir /tmp/build main.tex   # writes main.bbl
  3. python3 -I tools/md2tex.py DRAFT.md main.tex /tmp/build/main.bbl   # embedded list
  4. tectonic main.tex

Steps 1-2 are needed only when references.bib or the set of cited keys changes; the labels
in an existing main.bbl can be reused.

ICLR 2027 style (--iclr). Writes the submission version, built against the official,
unmodified style files in paper/iclr2027/. Citations and the reference list come from
references.bib through iclr2027_conference.bst (natbib author-year), as the template asks.
Run from paper/:

  python3 -I tools/md2tex.py --iclr DRAFT.md iclr2027/main.tex
  cd iclr2027 && tectonic main.tex
"""
import re
import sys

args = [a for a in sys.argv[1:] if a != "--iclr"]
ICLR = "--iclr" in sys.argv
src, dst = args[0], args[1]
bbl = args[2] if len(args) > 2 and not ICLR else None
md = open(src, encoding="utf-8").read()

# --- 1. citations: turn author-year text + ref marker into natbib commands -------------
CITES = []


def tok(cmd, keys):
    CITES.append(f"\\{cmd}{{{','.join(keys)}}}")
    return f"\x00C{len(CITES) - 1}\x00"


AUTH = r"[^()<>;\x00]{1,80}?"
YEAR = r"(?:19|20)\d{2}"
M = r"<!--ref:(\w+)-->"
# (A, 2020<!--ref:a-->; B, 2021<!--ref:b-->)  -> \citep{a,b}
md = re.sub(rf"\(({AUTH},\s+{YEAR}{M}(?:;\s+{AUTH},\s+{YEAR}{M})+)\)",
            lambda m: tok("citep", re.findall(M, m.group(1))), md)
# (Author et al., 2020)<!--ref:k-->  -> \citep{k}
md = re.sub(rf"\({AUTH},\s+{YEAR}\){M}", lambda m: tok("citep", [m.group(1)]), md)
# Author et al. (2020)<!--ref:k-->  -> \citet{k}
NARR = r"(?:(?:[A-Z]\.\s+)?[A-Z][\w\-À-ſ]+(?:\s+(?:et\s+al\.|and\s+[A-Z][\w\-À-ſ]+))?|van\s+Hasselt\s+et\s+al\.)"
md = re.sub(rf"{NARR}\s+\({YEAR}\){M}", lambda m: tok("citet", [m.group(1)]), md)
# Author et al., 2020<!--ref:k--> inside a longer parenthesis -> \citealp{k}
md = re.sub(rf"(?<=[(;]\s)([A-Z]{AUTH}),\s+{YEAR}{M}", lambda m: tok("citealp", [m.group(2)]), md)
md = re.sub(rf"(?<=;)\s*\n?\s*([A-Z]{AUTH}),\s+{YEAR}{M}", lambda m: " " + tok("citealp", [m.group(2)]), md)
left = re.findall(M, md)
if left:
    sys.exit(f"unconverted citations: {left}")

# --- 2. strip every remaining HTML comment (author notes, other markers) -----------------
md = re.sub(r"<!--.*?-->", "", md, flags=re.S)

# --- 3. inline conversion -----------------------------------------------------------------
MATHMAP = {"\u2212": r"\ensuremath{-}", "\u00d7": r"\ensuremath{\times}", "\u00b7": r"\ensuremath{\cdot}",
           "\u03b1": r"\ensuremath{\alpha}", "\u03b3": r"\ensuremath{\gamma}", "\u03bb": r"\ensuremath{\lambda}",
           "\u03c3": r"\ensuremath{\sigma}"}


# The ICLR template sets Times with 8-bit Type 1 fonts, which have no slot for raw Unicode
# letters under XeTeX, so the ICLR version spells them as LaTeX macros.
TEXTMAP = {"\u2013": "--", "\u2014": "---", "\u00e9": r"\'{e}", "\u00ed": r"\'{\i}",
           "\u00f3": r"\'{o}", "\u00e1": r"\'{a}", "\u00f1": r"\~{n}", "\u00e3": r"\~{a}",
           "\u00f6": r'\"{o}', "\u00fc": r'\"{u}', "\u0144": r"\'{n}"}


def esc(s):
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                 ("$", r"\$"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def inline(s):
    keep = []

    def hold(x):
        keep.append(x)
        return f"\x00K{len(keep) - 1}\x00"

    s = re.sub(r"`([^`]+)`", lambda m: hold(r"\texttt{" + esc(m.group(1)) + "}"), s)
    # subscripted symbols: S_gen, D_msg, C_static, sigma_plan
    s = re.sub(r"(?<![\w`])([A-Za-z\u03c3])_([a-z]+)\b",
               lambda m: hold(r"\ensuremath{" + (r"\sigma" if m.group(1) == "\u03c3" else m.group(1))
                              + r"_{\mathrm{" + m.group(2) + "}}}"), s)
    s = esc(s)
    s = re.sub(r'"([^"\n]+)"', r"``\1''", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s, flags=re.S)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s, flags=re.S)
    for a, b in MATHMAP.items():
        s = s.replace(a, b)
    if ICLR:
        for a, b in TEXTMAP.items():
            s = s.replace(a, b)
    s = re.sub(r"\x00K(\d+)\x00", lambda m: keep[int(m.group(1))], s)
    s = re.sub(r"\x00C(\d+)\x00", lambda m: CITES[int(m.group(1))], s)
    s = re.sub(r"(\d) ([sk]B?\b|GB\b)", r"\1~\2", s)   # keep "30 s", "8 GB" together
    return s


# --- 4. block conversion -----------------------------------------------------------------
FIGS = {
    "Figure 1": ("figures/fig1_system.pdf", "fig:system", r"\linewidth"),
    "Figure 2": ("figures/fig2_intervals.pdf", "fig:intervals", r"0.78\linewidth"),
    "Figure 3": ("figures/fig3_pods_vs_quality.pdf", "fig:pods", r"\linewidth"),
    "Figure 4": ("figures/fig4_stage3_screening.pdf", "fig:screening", r"0.9\linewidth"),
}


def table(caption_md, rows, label):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], cells[2:]
    ncol = len(head)
    spec = "l" + "r" * (ncol - 1)
    size, sep = (r"\footnotesize", "3pt") if ICLR else (r"\small", "4pt")   # ICLR text is 5.5 in wide
    out = [r"\begin{table}[t]", r"\centering", size, r"\setlength{\tabcolsep}{" + sep + "}",
           r"\caption{" + inline(caption_md) + "}", rf"\label{{{label}}}",
           rf"\begin{{tabular}}{{@{{}}{spec}@{{}}}}", r"\toprule",
           " & ".join(r"\textbf{" + inline(h) + "}" if i == 0 else inline(h) for i, h in enumerate(head)) + r" \\",
           r"\midrule"]
    for r in body:
        line = " & ".join(inline(c) for c in r) + r" \\"
        if r[0].startswith("M1") or r[0].startswith("CONST") or r[0].startswith("M3-self-loop F0") or r[0].startswith("M4, PPO"):
            out.append(r"\midrule")
        out.append(line)
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(out)


def figure(caption_md, name):
    path, label, width = FIGS[name]
    if ICLR:
        path = "../" + path
    cap = re.sub(r"^\s*\(`[^`]+`\)\.\s*", "", caption_md)   # drop the source-path note
    return "\n".join([r"\begin{figure}[t]", r"\centering",
                      rf"\includegraphics[width={width}]{{{path}}}",
                      r"\caption{" + inline(cap) + "}", rf"\label{{{label}}}", r"\end{figure}", ""])


lines = md.split("\n")
out, i, n = [], 0, len(lines)
para = []


STATEMENT_HEADS = {"Limitations": "Limitations", "Data and code availability": "Reproducibility statement",
                   "Ethics": "Ethics statement", "Author contributions (CRediT)": "Author contributions",
                   "Competing interests": "Competing interests", "AI-use statement": "AI use statement"}
in_statements = False


def flush():
    global para
    if para:
        text = " ".join(x.strip() for x in para)
        m = re.match(r"\*\*(.+?)\.\*\*\s*(.*)", text) if ICLR and in_statements else None
        if m and m.group(1) in STATEMENT_HEADS:
            out.append(r"\subsection*{" + STATEMENT_HEADS[m.group(1)] + "}")
            text = m.group(2)
        out.append(inline(text))
        out.append("")
        para = []


def list_block(start):
    """Parse a bullet or numbered list (one nesting level) from lines[start]."""
    items, j = [], start   # each item: [text, sub-items, paragraph after the sub-items]
    ordered = bool(re.match(r"^\d+\. ", lines[start]))
    tail = False
    while j < n:
        l = lines[j]
        if not l.strip():
            # a blank line followed by an indented plain line continues the current item
            if j + 1 < n and re.match(r"^ {2,3}[^\s-]", lines[j + 1]):
                tail = True
                j += 1
                continue
            break
        m0 = re.match(r"^(\d+\.|-) (.*)", l)
        m1 = re.match(r"^ {2,3}- (.*)", l)
        if m0:
            items.append([m0.group(2), [], ""])
            tail = False
        elif m1:
            items[-1][1].append(m1.group(1))
        elif tail:
            items[-1][2] = (items[-1][2] + " " + l.strip()).strip()
        else:   # continuation line
            if items[-1][1]:
                items[-1][1][-1] += " " + l.strip()
            else:
                items[-1][0] += " " + l.strip()
        j += 1
    env = "enumerate" if ordered else "itemize"
    res = [rf"\begin{{{env}}}"]
    for text, subs, after in items:
        res.append(r"\item " + inline(text))
        if subs:
            res.append(r"\begin{itemize}")
            res += [r"\item " + inline(s) for s in subs]
            res.append(r"\end{itemize}")
        if after:
            res.append(inline(after))
    res += [rf"\end{{{env}}}", ""]
    return "\n".join(res), j


title = None
in_refs = False
refs = []
while i < n:
    l = lines[i]
    if l.startswith("# "):
        flush(); title = l[2:].strip(); i += 1; continue
    if l.startswith("*Anonymous"):
        i += 1; continue
    if l.startswith("**Abstract.**"):
        flush()
        buf = [l.replace("**Abstract.**", "").strip()]
        i += 1
        while i < n and lines[i].strip():
            buf.append(lines[i].strip()); i += 1
        out += [r"\begin{abstract}", inline(" ".join(buf))]
        while i < n and not lines[i].startswith("**Keywords"):
            i += 1
        kw = [lines[i]]
        i += 1
        while i < n and lines[i].strip():
            kw.append(lines[i].strip()); i += 1
        kwt = " ".join(kw).replace("**Keywords:**", "").strip()
        if ICLR:   # one-paragraph abstract; keywords go in the OpenReview form
            out += [r"\end{abstract}", "", "% Keywords (OpenReview form): " + kwt, ""]
        else:
            out += ["", r"\medskip\noindent\textbf{Keywords:} " + inline(kwt), r"\end{abstract}", ""]
        continue
    if l.startswith("## "):
        flush()
        h = l[3:].strip()
        if h == "References":
            in_refs = True
            out += ["@@REFERENCES@@", ""]
            i += 1; continue
        in_refs = False
        in_statements = h == "Statements"
        if ICLR and in_statements:
            out += ["% End-of-paper statements, as the ICLR 2027 template places them.", ""]
        elif h.startswith("Appendix"):
            out += [r"\appendix", r"\section*{" + inline(h) + "}", ""]
        elif re.match(r"^\d+ ", h):
            out += [r"\section{" + inline(h.split(" ", 1)[1]) + "}", ""]
        else:
            out += [r"\section*{" + inline(h) + "}", ""]
        i += 1; continue
    if in_refs:
        if l.strip():   # one reference per blank-line-separated paragraph
            if not refs or not lines[i - 1].strip():
                refs.append(l.strip())
            else:
                refs[-1] += " " + l.strip()
        i += 1; continue
    if l.startswith(">"):
        flush()
        block = []
        while i < n and lines[i].startswith(">"):
            block.append(lines[i][1:].lstrip() if not lines[i][1:].startswith(" |") else lines[i][2:]); i += 1
        cap = [b for b in block if not b.startswith("|")]
        rows = [b for b in block if b.startswith("|")]
        captxt = " ".join(c.strip() for c in cap if c.strip())
        m = re.match(r"\*\*(Figure \d|Table \d)\.?\*\*\.?\s*(.*)", captxt)
        kind, rest = m.group(1), m.group(2)
        if kind.startswith("Table"):
            out.append(table(rest, rows, "tab:" + kind.split()[1]))
        else:
            out.append(figure(rest, kind))
        continue
    if re.match(r"^(- |\d+\. )", l):
        flush()
        blk, i = list_block(i)
        out.append(blk)
        continue
    if not l.strip():
        flush(); i += 1; continue
    para.append(l); i += 1
flush()


# --- 5. reference list ----------------------------------------------------------------------
def norm(s):
    return re.sub(r"[^a-z]", "", re.sub(r"\\.|[{}*]", "", s).lower())


def refbody(s):
    urls = []

    def hold(m):
        urls.append(r"\url{" + m.group(0) + "}")
        return f"\x00U{len(urls) - 1}\x00"

    s = re.sub(r"https?://\S+", hold, s)
    s = inline(s)
    return re.sub(r"\x00U(\d+)\x00", lambda m: urls[int(m.group(1))], s)


cited = {k for c in CITES for k in c[c.index("{") + 1:-1].split(",")}
if ICLR:
    refblock = "\\bibliography{../references}\n\\bibliographystyle{iclr2027_conference}"
    mode = "BibTeX (iclr2027_conference.bst)"
elif bbl is None:
    refblock = "\\bibliographystyle{apacite}\n\\bibliography{references}"
    mode = "BibTeX (apacite.bst)"
else:
    labels = dict((k, lab) for lab, k in re.findall(
        r"\\bibitem \[(.*?)\]\{%\n(\w+)\}\n\\APACinsertmetastar", open(bbl, encoding="utf-8").read(), re.S))
    bib = open("references.bib", encoding="utf-8").read()
    titles = {k: norm(t) for k, t in re.findall(
        r"@\w+\{(\w+),.*?\n\s*title = \{(.*?)\},\n", bib, re.S)}
    bykey = {}
    for r in refs:
        hits = [k for k, t in titles.items() if t in norm(r)]
        if len(hits) != 1:
            sys.exit(f"reference matched {hits}: {r[:70]}")
        bykey[hits[0]] = r
    for name, a, b in [("cited keys without a reference", cited, set(bykey)),
                       ("references never cited", set(bykey), cited),
                       ("references without a bbl label", set(bykey), set(labels))]:
        if a - b:
            sys.exit(f"{name}: {sorted(a - b)}")
    items = [f"\\bibitem [{labels[k]}]{{{k}}}\n\\APACinsertmetastar{{{k}}}%\n{refbody(r)}\n"
             for r in refs for k in [next(k for k, v in bykey.items() if v is r)]]
    refblock = ("% APA 7 reference list from DRAFT.md (audited in review/CITATION_AUDIT.md).\n"
                "% Labels for \\citet/\\citep come from apacite.bst run on references.bib.\n"
                "% APA 7 asks for left-aligned (not justified) references.\n"
                "\\begingroup\\raggedright\n\\begin{thebibliography}{}\n\n" + "\n".join(items)
                + "\n\\end{thebibliography}\n\\endgroup")
    mode = f"embedded APA 7 list ({len(items)} entries)"
out = [refblock if x == "@@REFERENCES@@" else x for x in out]

preamble = r"""% main.tex -- generated from paper/DRAFT.md by tools/md2tex.py (ARS Phase 7), 2026-12-07.
% Edit DRAFT.md and regenerate (see tools/md2tex.py), or edit this file directly once the
% venue template is chosen; references.bib holds the same 44 sources for a venue's own style.
% Build: tectonic main.tex   (XeTeX)
\documentclass[11pt,letterpaper]{article}
\usepackage[margin=1in]{geometry}
\usepackage{fontspec}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{enumitem}
\setlist{itemsep=1pt,topsep=3pt}
\usepackage[natbibapa]{apacite}
\usepackage[hidelinks]{hyperref}
\usepackage{xurl}
\usepackage{microtype}

\title{@@TITLE@@}
\author{Anonymous Author(s)}
\date{}

\begin{document}
\maketitle
"""
ICLR_PREAMBLE = r"""% main.tex -- ICLR 2027 submission version, generated from paper/DRAFT.md by
% tools/md2tex.py --iclr (ARS Phase 7), 2026-12-07. The style files in this folder are the
% official ICLR 2027 files, unmodified (iclr-2027-style-files.zip from media.iclr.cc, SHA-256
% 0d940dfa9398ae99a18f24a85a8a683f367204b6af6d17d2899e60a67102529e).
% Build: cd paper/iclr2027 && tectonic main.tex   (XeTeX; BibTeX on ../references.bib)
\documentclass{article} % For LaTeX2e
\usepackage{iclr2027_conference,times}
% XeTeX defaults to Unicode (TU) fonts, for which the times package has no Times. T1 selects
% the Type 1 Times that pdflatex uses, with a real underscore in code names such as sim_hpa;
% accented letters are LaTeX macros.
\usepackage[T1]{fontenc}

% Optional math commands from https://github.com/goodfeli/dlbook_notation.
\input{math_commands.tex}

\usepackage{hyperref}
\usepackage{url}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{enumitem}
\setlist{itemsep=1pt,topsep=3pt}
\usepackage{microtype}

\title{@@TITLE@@}

% Hidden by the style until \iclrfinalcopy; the submission shows "Anonymous authors".
\author{Anonymous authors}

%\iclrfinalcopy % Uncomment for camera-ready version, but NOT for submission.
\begin{document}

\maketitle
"""
keys = sorted(cited)
flags = ("% APA 7 uses et al. from the first citation; apacite follows APA 6 and lists up to five\n"
         "% authors the first time. \\shortcites gives every key the APA 7 short form.\n"
         "\\AtBeginDocument{\\shortcites{" + ",".join(keys) + "}}\n")
if ICLR:
    preamble = ICLR_PREAMBLE
else:
    preamble = preamble.replace("\\title{@@TITLE@@}", flags + "\n\\title{@@TITLE@@}")
tex = preamble.replace("@@TITLE@@", inline(title)) + "\n".join(out).rstrip() + "\n\n\\end{document}\n"
tex = re.sub(r"\n{3,}", "\n\n", tex)
open(dst, "w", encoding="utf-8").write(tex)
print(f"wrote {dst}: {len(CITES)} citation commands, {tex.count(chr(92) + 'begin{figure}')} figures, "
      f"{tex.count(chr(92) + 'begin{table}')} tables, {tex.count(chr(92) + 'section')} sections; "
      f"references: {mode}")
