# Short version for EuroMLSys 2027

Written 2026-12-16 from `../DRAFT.md`, which stays the full paper and the source of every number.

**The 2027 call was not out on that date.** EuroSys 2027 lists EuroMLSys among its workshops
(https://2027.eurosys.org/workshops.html; Rabat, the week of 19 April 2027, no online option).
This version follows the 2026 call (https://euromlsys.eu/): up to 6 pages with figures and
tables, 10-point, two columns, official SIGPLAN template, references not counted, an optional
appendix after the bibliography, single-blind review. The 2025 limit was also 6 pages. The 2026
deadline was 15 February, later moved to 24 February.

| File | Content |
|---|---|
| `main.tex`, `main.pdf` | The short version, in ACM's SIGPLAN template (`acmart`). Build: `tectonic main.tex` in this folder |
| `make_figure.py`, `fig_two_trainings.*` | Figure 2, drawn from `headroom/results/check_replay.json` |
| `check_short.py` | Checks numbers, table rows and sources against `../DRAFT.md` and `../references.bib` |

## Open before submission

- Read the 2027 call: page limit, template, review type, deadline and AI rule.
- Rebuild with the newest `acmart`. Tectonic supplies version 1.83 (February 2022). With it, the
  main text and the acknowledgments end on page 6, with about a dozen lines free. ACM's rights text
  is switched off and will take some space on page 1 after acceptance, so a few lines may have to go.
- The author's name, places and email are filled in (2026-12-26). Review was single-blind in 2026. If the
  2027 call asks for anonymous papers, take them out again.
- Generate the CCS concept codes at https://dl.acm.org/ccs if the paper is accepted.

The author last confirmed the short AI-use paragraph on 2026-12-20 (see `../AI_USE_DISCLOSURE.md`). If
its wording changes, ask again. Appendix A repeats the full statement, confirmed the same day.
