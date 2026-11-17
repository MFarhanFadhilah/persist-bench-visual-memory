# Jiwon - ablation & evaluation (E3M -> E3K/E3S -> E3R -> E3B -> E3D/E3G/E3S2 -> E3P)

| folder | what it is | findings |
|---|---|---|
| `2026-10-28_e3m-attention-maps/` | E3M: the region-level attention logging run on the kept and lost cases, the second-pass analyses, the results site | 1-16 |
| `2026-10-29_e3k-cut-e3s-screen/` | E3K: cutting the kept case's lookup of the input object; E3S: screening two replacement failure cases; the SAM2 tracker; block-by-block flow | 17-22 |
| `2026-11-04_key-view/` | the attention seen from the key side, per region | 23 |
| `2026-11-05_e3r-per-token/` | E3R: per-token key maps and hop maps on four clips; every per-token analysis; the block ledger page and the E3R page | 24-33 |
| `2026-11-05_e3b-boost/` | E3B: two interventions on the lost case's early read of the input object (both negative on the rule; test 2 keeps the tower drawn longer) | 34-36 |
| `2026-11-16_ground-truth-l18-replace/` | E3G (ORACLE): the requested spot reads the input object at kept's level at block 18 / 15-22; does the tower get drawn there? (prepared) | - |
| `2026-11-16_stable-flow-dropout/` | E3D: zero_branch on each group of three blocks for the first 11 steps; which groups change the lost case's placement? (ran 16-17 Nov; readout pending) | - |
| `2026-11-16_e3s2-comedy-screen/` | E3S2: is the Comedy flamingo case a true "lost" clip (camera follows, object gone)? Seeds 0-2, full clips; decides the memory-thread case (skipped: no media on the VM) | - |
| `2026-11-16_camera-prefix-patch/` | E3P: a camera patch in the x1.0 / x0.1794 pair (seed 1): blocks 0..b encode the x0.1794 camera; the smallest b that puts the tower in place is where the camera sets the layout (launching) | - |

Set where things are (see `../vmem_paths.py`):

```bash
export E3M_RESULTS=~/e3m_results          # outputs/ (from gs://persistbench-e3m-outputs/vmem-e3m/outputs), analysis/, ...
export E3M_MEDIA=~/e3m_media              # prepared case media (vmem.data.prepare)
export SAM2_CHECKPOINT=~/models/sam2/sam2.1_hiera_small.pt   # the two tracking scripts only
```

The tested analysis is `vmem/analysis/e3m.py`; these scripts are the one-off measurements behind the findings, and
nothing they read or write is in git. The full script table follows (what each writes is under `analysis/` or
`site/` in `$E3M_RESULTS`).

| Script | What it does | Writes |
|---|---|---|
| `verify_e3m.py` | Independent checks: regions vs the masks, the saved arrays against each other, R/P/decision recomputed | prints |
| `verify_pass2.py` | Checks of the "when / where / step 0 / stability" claims, with controls | prints |
| `render.py` | Montages of the saved maps over the frames the model saw | a PNG |
| `looking_back.py` | Where the hidden-frame object's attention goes, by destination; per-head picture | `analysis/looking_back.json` |
| `frame_matrix.py` | Generated frame x input frame attention matrices | `analysis/frame_matrix.json` |
| `breakdown.py` | Per generated frame: share on the input object (same moment / +-2 / further), rest of input, generated video | `analysis/breakdown.json` |
| `track_output_object.py` | SAM2 tracking of the object through each output, read from the E3R clips (kept, lost, Ll9U, YMZw; prompt: the input mask at frame 0) | `output_masks/<case>.npz` |
| `track_clip.py` | The same SAM2 tracking for any generated clip (used for the E3K conditions) | `output_masks/<name>.npz` |
| `key_view.py` | The attention seen from the key side: which regions of both videos read the input's object, at the 11 map steps, with each frame's near-ring tokens for the site's viewer | `analysis/key_view.json` |
| `e3r_flow.py` | E3R, per token: one-hop reading by region per block, the 0.5 rollout per block, exact-k hop profiles and the two-hop split, localisation inside the hidden frames, which input frame is read | `analysis/e3r_flow.json` |
| `e3r_frames.py` | E3R, frame by frame against the drawn object (the SAM2 track): reading on drawn / reference / rest, top-1% readers, x-centres, hidden-frame hop profiles | `analysis/e3r_frames.json` |
| `build_e3r.py` | The E3R page: per-step block tables, frame x block grids, hops, input-side pooling, the per-token sprites (needs the four tracks), then inlines the data into `e3r_template.html` | `analysis/e3r_page.json`, `site/e3r/` |
| `e3r_compare.py` | The four cases side by side: input object path, requested footprint, both cameras' rotation, the drawn object's track (when it leaves the requested position, when it disappears), and which input frame the drawn object reads | `analysis/e3r_compare.json` |
| `e3r_scenarios.py` | Failure scenarios per case, block and frame set: is there a signal reading the input object, is it localised, is it at the requested spot, the drawn spot or elsewhere, and how strong against kept; steps 0 / 10 / 30 | `analysis/e3r_scenarios.json` |
| `e3m_scenarios_q.py` | The same scenarios in the other direction, from E3M's maps: query = the object region at the requested position, keys = all tokens; on the input object, localised, own spot, which input frames; kept and lost | `analysis/e3m_scenarios_q.json` |
| `e3r_depth.py` | Per block and step, where the strongest readers of the input object sit: distance to the drawn, input and requested positions (where the camera-dependent placement first shows) | `analysis/e3r_depth.json` |
| `build_ledger.py` | The block ledger page: one row per block with the three measurements and a per-row conclusion, from `e3r_page.json`, `e3r_depth.json`, `e3m_scenarios_q.json`, `e3r_hops.json` (its Hops page), `ledger_viz.json` (Visualizer), `e3b_plan.json` (Test 1 / Test 2 tabs); inlines `ledger_template.html` | `analysis/ledger.json`, `site/ledger/` |
| `build_ledger_viz.py` | Sprites and masks for the ledger's Visualizer tab: the E3R one-hop sprites (Data 1 / 2) and new E3M sprites of the requested-spot region's maps per block and hidden query frame (Data 3, kept and lost, steps 0 and 10) | `analysis/ledger_viz.json`, `site/ledger/*.png` |
| `e3b_plan.py` | What E3B's two interventions touch, computed on the E3R maps before any boosted clip exists: test 1's queries and lift, test 2's real per-frame selection (structure, lowered, untouched), factors and before/after values; the ledger's Test 1 / Test 2 tabs | `analysis/e3b_plan.json` |
| `e3r_hops.py` | The hop maps by region after the last block: mass in exactly k = 1..30 hops and the two-hop split by first-hop region, per case and step; the split by block for the hidden-frame regions (the ledger's Hops page) | `analysis/e3r_hops.json` |
| `flow.py` | Attention rollout read against each destination's token share | `analysis/flow.json` |
| `early_blocks.py` | When a region reads the input at its own screen spot (per block, generated frame, step); E3K position shift | `analysis/early_blocks.json` |
| `flow_paths.py` | Flow composed block by block: where the input object's flow enters the generated video and by which route; the two-step route for every block pair | `analysis/flow_paths.json` |
| `e3k.py` | E3K's pre-registered outcome (tracked area vs baseline, decision rule) and PSNR/SSIM; frame tiles | `analysis/e3k.json`, `figures/e3k_frames.png` |
| `build_data.py`, `build_findings.py`, `build_explorer.py` | Page data: readout figures, findings figures, the map explorer (and its map files) | `site/*.json`, `site/maps/` |
| `build_site.py`, `site_template.html` | The results as one page with in-page tabs, from the data above and three figures | `site/index.html` |
| `*_template.html`, `template.html`, `videos.html` | The earlier separate pages, superseded by `site_template.html` | - |

