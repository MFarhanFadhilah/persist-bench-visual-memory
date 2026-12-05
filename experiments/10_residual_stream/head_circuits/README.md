# 10b · Head circuits: which heads read the input object, and what they write

| | |
|---|---|
| **Question** | Which attention heads read the input object into the hidden frames, and does what they write add to the object's direction? |
| **Answer** | The strongest readers of the input object are heads in block 18 (heads 5, 8 and 11), but their writes point against this direction, consistent with the knockout redrawing the object rather than removing it. |
| **Report § / Slide** | §8.2 · no slide |
| **Pre-registration** | none |
| **Registered?** | Exploratory, not pre-registered (one case, one seed; group means, not tokens) |
| **Author** | Shifeng |
| **Source** | `origin/docs/circuits-demo-e3m` @ `c1412c4`: `experiments/shifeng/2026-11-05_circuits-demo/` |
| **Review** | Shifeng, 4 Dec 2026 (T55) |

## Run

No generation. The scripts are one-off numpy scripts on E3M's logged states of the kept case (and the lost case as a
contrast); a few also read the ReCamMaster weights. Set `CIRCUITS_WORK` to a folder laid out as the log describes
(`gcs/kept/`, `gcs/lost/`, `e3m/maps/`, `ref/site.json`, `weights/step20000.ckpt`, `work/`) and run from `scripts/`:

```bash
cd experiments/10_residual_stream/head_circuits/scripts
python decode.py $CIRCUITS_WORK
python variables.py kept && python defuse.py kept
python export.py && python export2.py && python export3.py      # -> work/data.json
python headwrite.py kept && python export_wts.py                # -> work/wts_data.json
python circuits.py kept && python gate_heads.py                 # head-level numbers
python report_figures.py                                        # -> work/figures/a1..a4_*.png
```

To redraw the figures from the committed data alone: copy `results/wts_data.json` and `results/data.json.gz`
(gunzipped) into `$CIRCUITS_WORK/work/`, then `python report_figures.py`. Checked 4 Dec 2026: the four PNGs come out
pixel-identical to the ones in `results/figures/`:

```bash
mkdir -p $CIRCUITS_WORK/work && cp ../results/wts_data.json $CIRCUITS_WORK/work/
gunzip -c ../results/data.json.gz > $CIRCUITS_WORK/work/data.json
python report_figures.py
```

`e3m/maps/` and `ref/site.json` come from the E3M findings page, not from a script in this repository.

## Analyse

| Script | What it does |
|---|---|
| [`scripts/headwrite.py`](scripts/headwrite.py) | what each head writes when it reads the input object, against the object direction (block 18's anti-aligned writes) |
| [`scripts/circuits.py`](scripts/circuits.py), [`scripts/gate_heads.py`](scripts/gate_heads.py) | head-level routes into the hidden frames (direct: 18.5, 18.11, 18.8, …) |
| [`scripts/ov_test.py`](scripts/ov_test.py), [`scripts/qk_test.py`](scripts/qk_test.py), [`scripts/qk_test2.py`](scripts/qk_test2.py), [`scripts/wts.py`](scripts/wts.py) | the same reading rebuilt from the weights |
| [`scripts/variables.py`](scripts/variables.py), [`scripts/defuse.py`](scripts/defuse.py), [`scripts/decode.py`](scripts/decode.py), [`scripts/nmf_q.py`](scripts/nmf_q.py) | the object direction's channels, map decoding, an exploratory NMF |
| [`scripts/export*.py`](scripts/), [`scripts/report_figures.py`](scripts/report_figures.py) | the page's data and the figures a1–a4 |

Log, with caveats: [`logs/2026-11-05_circuits-demo.md`](logs/2026-11-05_circuits-demo.md).

## Outputs

No clips. The inputs are E3M's clip folders in `gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3M/baseline/`.

> **TODO T26 (all):** move the clips behind reported numbers to a permanent home and replace this `gs://` path.

## Results

| File | Origin | Matches report? |
|---|---|---|
| [`results/figures/a1–a4_*.png`](results/figures/) | `report_figures.py`, 2 Dec 2026 (Shifeng's summary of studies A–D); added 4 Dec 2026 | figures, not in the report |
| [`results/data.json.gz`](results/data.json.gz) (`work/data.json`, gzipped: 5.0 MB raw) and [`results/wts_data.json`](results/wts_data.json) | `export*.py` and `headwrite.py` + `export_wts.py`, 5 Nov 2026 (the circuits page's data) | yes: the top direct-route heads at step 10 are 18.5, 18.11, 18.8 (enrichment 18.9, 18.2, 16.6), and the copy score of heads 18.5, 18.8 and 18.11 is negative at steps 0, 10 and 30 (−0.08 to −0.26) |
| heads 18.5, 18.11, 18.8 as the direct route; every block-18 head anti-aligned when it reads the object | [`logs/2026-11-05_circuits-demo.md`](logs/2026-11-05_circuits-demo.md) | yes for heads 5, 8 and 11 ("point against this direction"). "Every block-18 head" is not exact for the copy score in `wts_data.json`: 18.2 at step 0 (+0.01) and 18.6 at step 30 (+0.13) are positive; the report does not claim every head |

## Known issues

- `wts.timestep` carries a `TODO: verify` against the pipeline, and the weights path was reviewed, not executed
  through the model (the log's caveats).
- See [`TODO.md`](../../../TODO.md) for T19 (all): the report's Appendix A should mark §8.2's analyses as exploratory.
