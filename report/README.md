# Final report (CS5787)

`main.tex` + `refs.bib` + `figures/`, in the ACM `acmart` class (`sigconf,nonacm`, two-column), matching
the team's section drafts.

**This branch's `report/` is the only copy to edit.** Other copies (a local, gitignored `report/` folder,
Overleaf, earlier PDF builds) are not kept in step with it ([T58](../TODO.md)).

Build (TeX Live; no latexmk needed):

```bash
cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Overleaf has `acmart` built in. A minimal local TeX Live needs it added once:
`tlmgr --usermode install acmart newtx inconsolata totpages ncctools comment draftwatermark fontaxes`, plus
`hyperxmp.sty` copied into `~/Library/texmf/tex/latex/hyperxmp/` (tlmgr refuses it in user mode).

Red bracketed notes are draft reminders; set `\draftfalse` in `main.tex` to hide them.
Bib entries marked `TODO: verify` in `refs.bib` were not checked against the papers.

## Figures

`figures/fig_downscale_qualitative.pdf` (Figure 1) and `figures/fig_following_by_block.pdf` (Figure 2) are
built by `figures/scripts/make_figures.py` (CPU only, needs `opencv-python` and `matplotlib`). Figure 1 reads the
lost-tower case media (`PB_CASE_DIR`) and the E3P step-10 previews and SAM 2 masks (`E3M_RESULTS`); Figure 2
reads `figures/data/following_by_block.json`, whose `_source` field says where the values come from. The
script also writes the numbers drawn in the figures to `figures/data/figure_numbers.json`.

`figures/fig_projection.pdf` (Figure 5a) and `figures/fig_rescued.pdf` (Figure 7) are read straight from the final
presentation (`DECK_PPTX`, default `report/Final Project Presentation.pptx`): slide 15's three projection diagrams,
and frames of slide 19's six GIFs (balanced-screen generations at x1.0, x0.1794 and the reference view). The deck is
about 100 MB and should stay out of git; keep it next to the report or point `DECK_PPTX` at it.
