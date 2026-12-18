# Citation audit (ARS Phase 5a)

Run 2026-12-07 on `paper/DRAFT.md`. Style: APA 7th, author-year, as set in `CONFIG.md`.
Outputs: the reference list in the draft's References section, and `paper/references.bib`
for the LaTeX version (natbib).

## Summary

| Metric | Count |
|---|---|
| In-text citations (ref markers) | 54 |
| Distinct cited keys | 44 |
| Reference list entries | 44 |
| In-text citations with no reference | 0 |
| References never cited | 0 |
| Citations with no ref marker | 0 |
| "and" or "&" in the wrong place | 0 |
| Entries with a DOI | 23 |
| Entries with no DOI, linked to arXiv, PMLR, USENIX, JSTOR or the Kubernetes page | 21 |
| Self-citations | 0 (0%) |
| Sources from 2022 or later | 16 of 44 (36%) |
| Retraction notices on Crossref | 0 |

## How each identifier was checked

- **23 DOIs:** each resolved on the Crossref API (HTTP 200). Titles, authors, volume,
  issue and pages were compared with `LITERATURE.md`. The only differences were accents
  and name particles ("van", "De"), where the entries were already right. No record
  carries a retraction or correction notice.
- **20 arXiv IDs:** all 20 returned by the arXiv API. Titles and authors match.
- **USENIX (FIRM, AWARE, Autothrottle):** each presentation page loaded. The page ranges
  in their BibTeX blocks match the entries.
- **PMLR (Albanie et al. eds., Karl et al., Nikishin et al.):** each page loaded. Page
  ranges come from its citation metadata.
- **Kubernetes page:** loaded; "last modified December 03, 2026".
- **Holm (1979):** the JSTOR page answered the automated check with a bot challenge. It
  was not bypassed. The entry rests on the web search recorded in `LITERATURE.md`
  (JSTOR 4615733).

The raw records were saved in the session scratchpad, not in the repository.

## Corrections made against `LITERATURE.md`

| # | Entry | Change | Source |
|---|---|---|---|
| 1 | schulman2016gae | Cited as an ICLR 2016 conference paper, not an arXiv preprint | A later arXiv version's PDF header reads "Published as a conference paper at ICLR 2016" (web search summary) |
| 2 | karl2024negative | Second author "Kemeter, M.", not "Kemeter, L. M."; pages 23256–23265 added | PMLR page metadata; the arXiv record lists "Lukas Malte Kemeter" |
| 3 | nikishin2022primacy | PMLR volume 162 and pages 16828–16847 added | PMLR page metadata |
| 4 | Six "et al." entries (andrychowicz, gan, harris, johannink, paszke, towers) | Full author lists, from Crossref or arXiv. APA lists the first 19 and the last author when there are 21 or more (gan, harris, paszke) | Crossref, arXiv |
| 5 | Crossref-only proceedings | Publisher added (ACM, IEEE, ACL, USENIX Association, PMLR) | Crossref, proceedings pages |
| 6 | kubernetes2026hpa | Reference author written "Kubernetes Authors", to match the in-text form | Page footer reads "The Kubernetes Authors" |

## Flagged for your review

| # | Entry | Issue | Suggested action |
|---|---|---|---|
| 1 | NeurIPS papers (Agarwal, Paszke, Rajeswaran, van Hasselt) | Volume given, but no page range or proceedings link: neither was checked | Add them from the NeurIPS proceedings site if the venue wants pages |
| 2 | ICLR papers (Andrychowicz, Brody, Engstrom, Kingma, Schulman 2016) | Linked to arXiv, the version that was checked, not to OpenReview | Fine for most venues; switch to OpenReview links if asked |
| 3 | towers2024gymnasium | Cited as a 2024 arXiv preprint; the arXiv comment says it was accepted at NeurIPS Datasets and Benchmarks 2025 | Cite the NeurIPS version once its record can be checked |
| 4 | zhang2026rlscale, xu2025survey | arXiv preprints with no journal reference | Already described as a preprint in the text (Zhang et al.); recheck before submission |
| 5 | Six sources from before 2016 | Cho (GRU), Efron (bootstrap), Holm, Kingma (Adam), Katsikopoulos (MDPs with delays), Lorido-Botran (review) | All are cited for a method or as a field review; no action needed |
| 6 | arXiv preprint years | Dated by first posting, to match the in-text years | Keep consistent if a venue asks for the version year |

## Not checked

- No page or quotation checks: the draft quotes no source directly.
- The Retraction Watch database was not searched separately; Crossref update notices were.

## After the LaTeX conversion (ARS Phase 7, 2026-12-07)

Building `main.tex` showed two in-text APA 7 errors that this audit missed. Both are fixed
in `DRAFT.md`:

| # | Where | Change | APA 7 rule |
|---|---|---|---|
| 7 | Two multi-citations (Section 2 on implementation choices; Appendix F) | Reordered to (Andrychowicz et al., 2021; Engstrom et al., 2020) and (Harris et al., 2020; Paszke et al., 2019) | Works in one parenthesis go in reference-list order |
| 8 | Five citations of the two Zhang papers | "G. Zhang et al. (2026)" four times and "(Y. Zhang et al., 2021)" once | First authors who share a surname get their initials in every citation |

The reference list in `main.pdf` is this list, not apacite's output. `apacite.bst`
follows APA 6: it cuts author lists at seven, prints "Retrieved from" and "doi:", and
lowercases proceedings titles ("ieee", "acm"). `tools/md2tex.py` therefore embeds the
44 entries of the draft's References section and takes only the citation labels from
apacite, so `\citet` and `\citep` still print APA 7 forms (et al. from the first
citation, "&" inside parentheses, initials for the two Zhangs). `references.bib` is
unchanged, for use with a venue's own style.

## For the ICLR 2027 version (2026-12-07)

The ICLR template builds its reference list from `references.bib`, so two changes were made
there. Neither changes what a reference says:

| # | Entry | Change | Source |
|---|---|---|---|
| 9 | qiu2023aware | Full given names instead of initials (Haoran Qiu, Weichao Mao, Chen Wang, Hubertus Franke, Alaa Youssef, Zbigniew T. Kalbarczyk, Tamer Başar, Ravishankar K. Iyer). With initials only, the ICLR style printed "H. Qiu, W. Mao, ..." and sorted AWARE before FIRM | USENIX ATC '23 presentation page |
| 10 | All entries | Accented letters written as BibTeX special characters (`{\'e}`, `{\~n}`, ...), so the file is ASCII and works with the template's 8-bit Times fonts | (encoding only) |

## Addendum, 2026-12-16: four sources for the imitation study

`ross2011dagger`, `tuli2023cilp`, `hakimzadeh2021imita` and `bai2024drpc` were added for
Sections 2 and 7, which makes 48 cited keys and 48 references. The three DOIs resolved on
the Crossref API, and the titles, authors, volumes, issues and pages match. Ross et al. was
checked against its PMLR page. None carries a retraction or correction notice on Crossref
(PMLR papers have no Crossref record). Read scopes are in `LITERATURE.md`. The counts in the
summary above are from 2026-12-07.

## Addendum, 2026-12-17: two sources for the test on real traffic

`arlitt1998worldcup` and `shahrad2020serverless` were added for Section 8, which makes 50 cited keys
and 50 references. Neither has a DOI. Authors, title, year and pages of Shahrad et al. were checked
against the metadata of its USENIX page. The World Cup entry follows the reference that the logs'
own page asks for, with the page's address instead of the old one it prints. That page also asks for a copy of any
publication that uses the logs. Read scopes are in `LITERATURE.md`.
