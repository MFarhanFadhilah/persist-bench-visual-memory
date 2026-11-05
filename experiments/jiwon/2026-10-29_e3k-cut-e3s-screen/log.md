# E3K - cutting the kept case's lookup of the input object; E3S - screening replacement failure cases

- **Owner:** Jiwon · **Started:** 2026-10-29 · **Status:** closed
- **Question:** does the kept case need block 18's (or blocks 15-25's) lookup of the input object to keep the object
  in the hidden frames? Is there a case whose output follows the camera but still loses the object?
- **Pre-registration:** `prereg/E3K.md`; E3S as a screen (no outcome pre-registered).
- **Run:** E3K, `configs/e3k_knockout.yaml`, kept case, conditions `baseline`, `cut_b18`, `cut_b15_25`,
  `random_b15_25` (`mask_object_attention`: every generated token of the hidden frames loses the input object's keys,
  all steps, both CFG passes); E3S, `configs/e3s_screen.yaml`, two candidates (`Entertainment_Ll9U_MyJ-fw_0000007_obj_0002`,
  `Howto_Style_YMZwrwxbEsA_0000002_obj_0001`). GCP L4, 33-34 min per clip, six clips, ~$3. Outputs in the bucket
  under `outputs/E3K/` and `outputs/E3S/`.
- **Code state:** vmem `431e300`, ReCamMaster `fcf98bc`.
- **Checks:** the E3K baseline is byte-identical to E3M's kept clip; every cut output differs; the cut's token sets
  re-verified on 2026-11-05 (7800 queries, input-mask keys, exact masked softmax, all steps, both passes).
- **Results:** neither cut removes the object (hidden-frame tracked area 0.98 of the baseline; decision rule needs
  <= 0.5); the cut redraws the object region (inside-object SSIM 0.70 / 0.88 vs 0.94 random). SAM2 tracks of every
  output (`track_output_object.py`): kept holds the building near the requested position; lost slides the tower
  right from frame 1 and loses it by frame ~15; the requested cameras hold still in both, only kept's output does.
  Both E3S candidates turned out (2026-11-05) to be placement failures of the lost kind.
- **Findings:** 17-22 in `docs/e3m_notes.md`.
- **Files:** `scripts/` - `e3k.py` (the E3K outcome), `track_output_object.py` (SAM2 track of any of the clips;
  also used by E3R and E3B), `track_clip.py`, `flow.py`, `flow_paths.py` (block-by-block flow), `early_blocks.py`
  (the early-block anchoring measure, finding 22).
- **Follow-ups:** the per-token direction (E3R); a full-route cut (blocks 10-26 plus the drawn object as keys).
