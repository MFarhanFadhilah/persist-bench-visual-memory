# Circuits reading of E3M (5 Nov 2026) — Shifeng, with Claude

Exploratory, not pre-registered. These are the analysis scripts behind the private page "Decompiling ReCamMaster's
Memory" (https://claude.ai/artifact/6gncJ6DTeUAjB572aZu47Z). Until now they were published only inside that page;
this folder records them in the repo, unchanged, so the numbers on the page can be traced. They are one-off
numpy scripts, not ported into `vmem/`, with no tests.

## What it asked

Olah's "variables and privileged basis" reading applied to E3M's logged states of the kept case
`People_Blogs_4AEMa_Zt4_4_0000007_obj_0000` (seed 0, 50 steps, CFG 5, repo 8863939, ReCamMaster fcf98bc), with the
then-lost case `Film_Animation_vwTFMeeFads_0000017_obj_0003` as a contrast.

## What it found (as of 5 Nov; see the caveats)

- Gate (share of a head's attention on the input video) is about 90 % set by the head and 7-9 % by the frame;
  where in the input it lands is set by the region kind (`export3.py`).
- Within-block variance across heads is larger than between-block variance, so heads are the better unit
  (`circuits.py`).
- Three routes into the hidden frames: direct (18.5, 18.11, 18.8, ...), hop 1 (18.10, 10.10, ...) and hop 2
  (13.0, 7.1, 2.2, ...). Hop 2 is confounded with position, because the requested-view object barely moves.
- The object direction lives in 5-140 effective channels of 1536 (`variables.py`; later formalised in
  `vmem/analysis/object_direction.py`, branch `docs/object-direction`).
- Weights (`step20000.ckpt`, KwaiVGI/ReCamMaster-Wan2.1): rebuilding block b's attention write from weights and
  measured group-mean attention matches E3M's measured write (block 18 difference cos 0.88-0.93, `ov_test.py`).
  QK-from-weights predicts direct reading with Spearman 0.49 / 0.71 / 0.79 at steps 0 / 10 / 30 over 348 heads
  (`qk_test.py`, `qk_test2.py`), but misses 18.5 and 18.11.
- Every block-18 head writes anti-aligned with the building direction when it reads the building (cos -0.04 to
  -0.41), and block 18's own write onto that direction is small (0.02-0.08 of the input's contrast); bigger writers
  are 17.1 (-), 14.0 (+), 13.0 (+), 29.11 (-) (`headwrite.py`).

Caveats: one case, one seed; group means, not tokens; `wts.timestep` carries a `TODO: verify` against the pipeline;
the weights path was reviewed against `wan_video_dit.py` at fcf98bc, not executed through the model.

## Running it

Set `CIRCUITS_WORK` to a folder laid out as:

    gcs/kept/, gcs/lost/   E3M clip folders from gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3M/baseline/
                           (logs.npz, meta.json, attn_groups_{mass,value_mass,residual,attention_write}.npy)
    e3m/maps/              the E3M findings page's maps/{kept,lost}_sNN.txt (head-averaged token maps)
    ref/site.json          the E3M findings page's inline SITE object (frames, masks, per-head summaries)
    weights/step20000.ckpt ReCamMaster weights (for wts.py, ov_test.py, qk_test*.py, headwrite.py, export_wts.py)
    work/                  outputs

Run from `scripts/`. Order: `decode.py <CIRCUITS_WORK>` (maps -> work/maps_*.npy), `variables.py kept|lost`,
`defuse.py kept|lost`, `export.py`, `export2.py`, `export3.py` (-> work/data.json, the page's data).
`headwrite.py kept` then `export_wts.py` (-> work/wts_data.json). `circuits.py <case>` and `gate_heads.py` print the
head-level numbers quoted on the page; `nmf_q.py` is the exploratory NMF of the maps (not on the page).
`report_figures.py` (added 2 Dec) draws the static figures of the summary report from `work/data.json` and
`work/wts_data.json` (-> `work/figures/a1..a4_*.png`).

Group ids follow `vmem/analysis/e3m.py`: gid = (video * 21 + frame) * 3 + kind; video 0 = output, 1 = input;
kind 0 object, 1 near ring, 2 background. Route definitions follow E3M's `path_strengths`.
