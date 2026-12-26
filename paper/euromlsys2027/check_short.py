"""Check the short version against the full paper.

    python3 -I paper/euromlsys2027/check_short.py

check_numbers.py compares DRAFT.md's numbers with the result files. This script closes the
gap to main.tex: every number here must occur in DRAFT.md, every table row must match one
row of a DRAFT.md table, and every citation must be in references.bib. It cannot tell
whether a sentence uses a number correctly; that still needs reading.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NUM = re.compile(r"[+\-]?\d[\d,]*(?:\.\d+)?(?:e-?\d+)?")


def numbers(text):
    text = text.replace("\u2212", "-")
    text = re.sub(r"(?<=\d)\s*(?:--|\u2013)\s*(?=\d)", " ", text)      # ranges: 42--77
    text = re.sub(r"(?<=[\w\]])-(?=\d)", " ", text)                     # dates, "top-7"
    return [n.strip(",") for n in NUM.findall(text)]


def plain(n):
    return n.lstrip("+")


tex = (HERE / "main.tex").read_text(encoding="utf-8")
body = tex[tex.index(r"\newcommand{\paperabstract}"):tex.index(r"\bibliographystyle{ACM")] + \
    tex[tex.index(r"\appendix"):]
body = re.sub(r"(?<!\\)%.*", "", body)
body = re.sub(r"\\ccsdesc\[\d+\]", "", body)      # the template's relevance weight, not a result
body = re.sub(r"\\email\{[^}]*\}", "", body)       # an address, not a result
cites = {k.strip() for c in re.findall(r"\\cite[tp]?\{([^}]+)\}", body) for k in c.split(",")}
bib = set(re.findall(r"^@\w+\{(\w+),", (HERE.parent / "references.bib").read_text(encoding="utf-8"), re.M))
tables = re.findall(r"\\midrule(.*?)\\bottomrule", body, re.S)
body = re.sub(r"\\(?:cite[tp]?|ref|label|includegraphics|setlength|url|vspace|begin\{tabular\})"
              r"(?:\[[^\]]*\])?\{[^}]*\}(?:\{[^}]*\})?", " ", body)
body = body.replace(r"\minus", "-").replace(r"\,", " ").replace(r"\%", "%")

draft = (HERE.parent / "DRAFT.md").read_text(encoding="utf-8")
full = re.sub(r"<!--.*?-->", "", draft, flags=re.S)
known = {plain(n) for n in numbers(full)}
bad = sorted({n for n in numbers(body) if plain(n) not in known})

rows = [numbers(" ".join(l.strip("> |").split("|")[1:])) for l in full.split("\n") if l.startswith("> |")]
badrows = []
count = 0
for t in tables:
    for line in t.replace(r"\minus", "-").split(r"\\"):
        line = re.sub(r"\\midrule", "", line).strip()
        if "&" not in line:
            continue
        count += 1
        name, rest = line.split("&", 1)
        want = [plain(n) for n in numbers(rest)]
        if not any(all(w in [plain(x) for x in r] for w in want) for r in rows):
            badrows.append(name.strip())

print(f"{len(set(numbers(body)))} different numbers, {count} table rows, {len(cites)} sources")
print("numbers not in DRAFT.md:", bad or "none")
print("table rows that match no row in DRAFT.md:", badrows or "none")
print("sources not in references.bib:", sorted(cites - bib) or "none")
sys.exit(bool(bad or badrows or cites - bib))
