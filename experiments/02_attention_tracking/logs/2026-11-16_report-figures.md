# 2026-11-16 report figures (Direction 1, preliminary results)

- **Question:** what do the attention results so far look like, in four figures a reader outside the project can
  follow (κ by block, κ heatmaps, following by block, the two boosts)?
- **Pre-registration:** analysis of existing data, no new clips. Re-reads E3M (`prereg/E3M.md`), E3R (amendment 6)
  and E3B (`prereg/E3B.md`); nothing here changes a pre-registered outcome.
- **Run:** none. CPU only, from `$E3M_RESULTS` (`~/e3m_results`): `outputs/E3M/baseline`, `outputs/E3R/baseline`,
  `output_masks/{kept,lost}.npz`, `analysis/{e3r_flow,e3b_results}.json`. Cases: kept
  `People_Blogs_4AEMa_Zt4_4_0000007_obj_0000`, lost `Film_Animation_vwTFMeeFads_0000017_obj_0003` (a camera failure
  at translation x1.0, see the notes' Corrections log of 16 Nov). Step 10, block 18 where one is fixed.
- **Code state:** repo at `565d008` plus this folder (uncommitted). matplotlib is not a repo dependency: it was
  installed into a scratch folder and put on `PYTHONPATH`.
- **Checks:** the following ratio is recomputed per block with `verify_pass2.py`'s V2 code; kept, step 10: median of
  blocks 15-25 6.52 (notes, finding 1: 6.5), block 18 10.0 (finding 1: "about 10x"), background 0.44 (0.3-0.6).
  κ by block is read from `e3r_flow.json` (E3R's own analysis of the key maps); block 18's 10.7 on O_ref agrees with
  finding 28's 8-12x per hidden frame. E3B tracks and outcomes are `e3b_results.json` unchanged (findings 35-36).
- **Results** (all step 10, conditional pass; κ = head-averaged attention on the input object, x uniform):
  - κ on O_ref in kept's hidden frames peaks at block 18 (10.7; rest of those frames 0.64), then 22 (7.7), 24 (6.3),
    15 (5.6), 23 (5.4); 14 of 30 blocks >= 2. Lost: <= 0.74 at every block (its O_ref holds no tower).
  - Block 18 heatmaps, kept hidden frames 16 / 18 / 20: O_ref 12.3 / 11.4 / 7.9, O-hat 17.4 / 17.4 / 14.3, rest
    0.37 / 0.38 / 0.34. Lost frames 4 / 8 / 12: O-hat 8.9 / 6.8 / 3.3, O_ref 3.5 / 0.3 / 0.1.
  - Following ratio, kept O_ref: >= 2 from block 6 on (except 8, 9, 28), median 6.5 over blocks 15-25, block 18 10.0;
    kept background 0.44; lost O_ref 0.74 (medians over 15-25).
  - E3B (lost): IoU with O_ref over latent 4-14 0.017 (no boost) / 0.017 (block 1) / 0.019 (blocks 2-3); hidden frames
    with the object 2 / 0 / 5; last frame drawn 16 / 12 / 19.
- **Reading:** as in findings 1, 11, 28, 35, 36; nothing new.
- **Findings:** none new.
- **Fig 5 (added 16 Nov), the blocks 2-3 boost as pictures.** (a) One boosted call, block 3, step 0, generated
  frame 14, from the boosted clip's own logged key map (logging recomputes attention from q and k, so this is what
  the selection saw before the boost). The selection is rerun with the run's own function
  (`contiguous_queries_per_frame`) and settings: it picks frames 1, 2, 3 and 14 at this call, as amendment 3's
  plan predicted; frame 14 has 103 raised tokens (mean κ 1.07 -> 7.0) and 27 capped (mean 1.12 -> <= 1). The
  "after" panel is a head-averaged approximation (the run lifts each head separately). Only step 0 lies inside both
  the boost window (steps 0-9) and the logged steps (0, 10, 30), so the other nine boosted steps cannot be drawn.
  (b) Finished clips, latent frames 12-18, tracked tower size no boost / boost: 196 / 368, 61 / 248, 30 / 146,
  14 / 69 tokens (finding 36's numbers).
- **Fig 6 (added 16 Nov), the hop maps.** E3R hop maps, step 10, after block 29 (every path of the pass). (a)
  Per-token maps of one hidden frame (kept 18, lost 17): 1 hop, 2 hops with the first hop inside X_vo, 2 hops through
  a token outside X_vo (the 2-hop map minus the "via input object" row), 3 hops. (b) and (c) are `e3r_hops.json`
  unchanged (finding 28c and its 5 Nov addendum): kept O_ref hidden h_1..h_3 2.45 / 2.77 / 2.47, below uniform from
  k = 10 (1.04 at k = 9); generated rest 0.25 / 0.63 / 0.90; lost O_ref 0.34 / 0.58 / 0.72. Two-hop split, kept O_ref:
  X_vo itself 1.25, O_ref visible 0.47, O_ref hidden 0.45, generated rest 0.32, input rest 0.27, so direct (1 hop +
  pooled) 3.70 vs through other tokens 1.51 (the addendum's "reference footprint 3.70 / 1.51"). Lost 0.48 / 0.44.
- **Files:** `scripts/report_figures.py` (figures 1-4 and `figures/numbers.json`); `scripts/boost_figure.py`
  (figure 5 and `figures/numbers_fig5.json`); `scripts/hop_figure.py` (figure 6 and `figures/numbers_fig6.json`);
  `scripts/_paths.py` (shim). Figures: `figures/fig1_kappa_by_block`, `fig2_kappa_maps_b18`,
  `fig3_following_by_block`, `fig4_boost_tracks`, `fig5_boost_and_suppression`, `fig6_hops` (.png, .pdf); figures 1
  and 3 also as `_col` (one column of the ACM two-column milestone, `docs/milestone/`; same data, numbers.json
  unchanged); for the milestone also `fig5_boost_outcome` (figure 5's panel b alone) and `fig6_hops_count_col`
  (figure 6's panel b alone, one column), numbers_fig5/6.json unchanged.
- **Follow-ups:** none.
