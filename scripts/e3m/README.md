# E3M analysis scripts

One-off scripts behind the second-pass findings in `docs/e3m_notes.md` and the results page. They read the clips
as copied from the bucket and write tables, figures and page data next to them; nothing they touch is in git.
The tested analysis is `vmem/analysis/e3m.py`; moving the measures below into it, with tests, is a listed next step.

Set where things are (see `_paths.py`):

```bash
export E3M_RESULTS=~/e3m_results          # outputs/ (from gs://persistbench-e3m-outputs/vmem-e3m/outputs), analysis/, ...
export E3M_MEDIA=~/e3m_media              # prepared case media (vmem.data.prepare)
export SAM2_CHECKPOINT=~/models/sam2/sam2.1_hiera_small.pt   # track_output_object.py only
```

| Script | What it does | Writes |
|---|---|---|
| `verify_e3m.py` | Independent checks: regions vs the masks, the saved arrays against each other, R/P/decision recomputed | prints |
| `verify_pass2.py` | Checks of the "when / where / step 0 / stability" claims, with controls | prints |
| `render.py` | Montages of the saved maps over the frames the model saw | a PNG |
| `looking_back.py` | Where the hidden-frame object's attention goes, by destination; per-head picture | `analysis/looking_back.json` |
| `frame_matrix.py` | Generated frame x input frame attention matrices | `analysis/frame_matrix.json` |
| `breakdown.py` | Per generated frame: share on the input object (same moment / +-2 / further), rest of input, generated video | `analysis/breakdown.json` |
| `track_output_object.py` | SAM2 tracking of the object through each output (prompt: the input mask at frame 0) | `output_masks/<case>.npz` |
| `build_data.py`, `build_findings.py`, `build_explorer.py` | Data for the results page, the findings page and the map explorer | `site/` |
| `*_template.html`, `template.html` | The pages; the builders' output is substituted for `__DATA__` | - |
