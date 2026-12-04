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
`tlmgr --usermode install acmart newtx libertine mweights inconsolata totpages ncctools comment draftwatermark
fontaxes`, plus `hyperxmp.sty` copied into `~/Library/texmf/tex/latex/hyperxmp/` (tlmgr refuses it in user mode).
On TeX Live 2023 add `--repository https://ftp.math.utah.edu/pub/tex/historic/systems/texlive/2023/tlnet-final`.
The figures also use `pgfplots`, `tabularx` and `float` (in any full TeX Live).

`\todo{}` notes render in red only with `\drafttrue`; the submitted build uses `\draftfalse`. Every `refs.bib`
entry was checked against arXiv and, where published, the venue's proceedings (December 2026).

## Figures

`figures/fig_downscale_qualitative.pdf` (Figure 1) and `figures/fig_following_by_block.pdf` (Figure 4) are
built by `figures/scripts/make_figures.py` (CPU only, needs `opencv-python` and `matplotlib`). Figure 1 reads the
lost-tower case media (`PB_CASE_DIR`), the E3P step-10 previews and their SAM 2 tracks
(`$E3M_RESULTS/output_masks`, the same files as the appendix figures); Figure 4
reads `figures/data/following_by_block.json`, whose `_source` field says where the values come from. The
script also writes the numbers drawn in the figures to `figures/data/figure_numbers.json`.

Appendix C's qualitative figures (`figures/fig_app_depth.jpg`, `fig_app_downscale.jpg`, `fig_app_blocks.jpg`;
Figures 8-10) are built by `figures/scripts/appendix_figures.py` from the E3O and E3P step-10 previews, their SAM 2
tracks (`$E3M_RESULTS/output_masks`), `analysis/e3p_results.json` and the case media (`PB_MEDIA_DIR`). They are 300 dpi
JPEGs because lossless PDFs of the video frames come to ~10 MB; the per-frame IoUs drawn are written to
`figures/data/appendix_numbers.json`.

Figure 5 is drawn in TikZ/pgfplots in the report's own fonts: `figures/projection.tex` (5a, a camera's top view
and the image it sees under a turn and a sideways move) and `figures/depth_evidence.tex` (5b, the data: Table 2's shifts and the E2-RT odds ratios, with their
sources in its header comment). `figures/fig_rescued.pdf` (Figure 7) is read straight from the final
presentation (`DECK_PPTX`, default `report/Final Project Presentation.pptx`): frames of slide 19's six GIFs (balanced-screen generations at x1.0, x0.1794 and the reference view). The deck is
about 100 MB and should stay out of git; keep it next to the report or point `DECK_PPTX` at it.
