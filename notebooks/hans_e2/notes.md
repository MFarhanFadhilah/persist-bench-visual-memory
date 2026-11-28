# hans_e2 — working log (Hans)

Branch `hans_e2` (from `hans-model-experiments` at `f6e1ace`). Paths: `ARCHIVE=~/pb_archive/motion_persistence_v7_sampled_2k`,
`E3M_RESULTS=~/e3m_results`. No outcome value is opened before its entry in `PREREG.md` is committed.

## Done (one line per task, with its commit)
- T0 (28 Nov 2026): skeleton, `e1.py` (loads hans_e1 modules by path), `scripts/used_cases.py` -> `used_cases.csv`
  (210 uids in 185 videos, plus 2 videos named without a uid: 187 used videos; Phase 3/5/6 and E2C all covered). `22b237c`.

## T1a — score-free archive_camera_paths.csv (prepared 28 Nov 2026; WAITING for Hans's OK, not applied)
- The change is prepared in a scratch worktree, not in this tree. Patch (code only, without the CSV body, which would
  print the removed score values): the scratchpad file `t1a_code.patch` named in the hand-over message.
- What it does: `archive_camera_paths.csv` keeps `subset, uid, path, sideways, up, forward, net_right, net_up,
  net_forward, direction` and drops `rcm_inv, rcm_vis, gen3c_inv, gen3c_vis`. New `hans_e1/archive_scores.py`
  (`with_scores`) joins those four columns in memory from `per_case_scores.csv`, with the definitions
  `hans_e1_camera_paths.archive_check` used. `depth_check.py compare`, `select_cases.py`, `start_check.py compare`
  and `depth_check.ipynb` get a `--scores` argument (default `data/raw/per_case_scores.csv`). `start_motion.py`,
  `case_geometry.py`, `check_units.py` and `extract_first_frames.py` already read camera columns only. Tests:
  `test_archive_scores.py` (3 new); hans_e1's suite 176 passed, 1 skipped (as before plus the 3).
- Checks run (no value printed): the join reproduces all four columns on all 1,903 rows (within the CSV's 4-decimal
  rounding); `start_check.py compare` on the new table gives a byte-identical `start_check_result.txt`.
- On OK: copy the scored file to `data/raw/archive_camera_paths_scored.csv` (gitignored; identical to
  `$E3M_RESULTS/p4/archive_camera_paths_scored.csv`), apply the patch, commit in hans_e1.
- Not fixed by this: git history still holds the scored file (commit 661a227 onward, and the branch is pushed).
  Removing it from history needs a history rewrite and a force-push; that is Hans's and the team's call.

## T1b — do ReCamMaster's training trajectories start at the input camera's pose? (28 Nov 2026)
Read at the pinned ReCamMaster commit `fcf98bc` (`extern/ReCamMaster`, fetched with `git submodule update --init`;
nothing edited).

**Answer: no, not by construction.** In training the target camera is given relative to the CONDITION (input)
camera's first pose, so the target's first pose is whatever offset the two cameras have at frame 0. It is the
identity (zero shift, zero turn) only if both cameras share their frame-0 pose. At inference the preset trajectories
are given relative to the target's OWN first pose, so they always start at the identity.
- `train_recammaster.py:223-226`: the condition view is a random other camera of the same scene
  (`cond_idx = random.randint(1, 10)`, different from the target's `tgt_idx`).
- `train_recammaster.py:238-248`: both cameras' poses are read at frames `range(81)[::4]` (21 latent poses) from
  `cameras/camera_extrinsics.json`, axes permuted (`c2w[:, [1, 2, 0, 3]]`, y flipped) and translations divided by
  100.
- `train_recammaster.py:251-254`: `get_relative_pose([cond_cam_params[0], tgt_cam_params[i]])` and
  `train_recammaster.py:192-205`: pose_i = inv(cond c2w at frame 0) @ target c2w at frame i. The condition
  camera's own later poses are never given to the model; only its frame-0 pose sets the origin.
- `inference_recammaster.py:145-148`: at inference, `get_relative_pose([tgt_cam_params[0], tgt_cam_params[i]])`,
  i.e. relative to the target's own frame 0, so pose 0 is the identity.
- The example preset file (`example_test_data/cameras/camera_extrinsics.json`, 10 cameras): all 10 start at the same
  position with 0.00° turn between them; cams 1-4 only turn (19.9° / 9.9°), cams 5-10 move 1.0-2.1 units (after
  /100), turning 0-29.8°.
- vmem's convention (`vmem/data/inputs.py:83-94`, `vmem/data/cameras.py:44-55`, used by
  `vmem/models/recammaster.py:202-204`): poses relative to the first INPUT pose when `camera_reference` is set,
  i.e. the training convention. For PersistBench cases this gives shift 0 and a turn of 1.3-25.8° at frame 0
  (hans_e1 start check: start_shift 0 in all 1,903 cases).
- **Not verified (TODO: verify):** whether the training data's cameras (MultiCamVideo) share their frame-0 pose. The
  code allows any offset; only the dataset can say. If they do share it, training always started with zero shift and
  zero turn, and the 1-26° start turn of the PersistBench cases is outside training. If they don't, a start offset
  is in distribution. hans_e1's E2 diagnostic ("frame 0 is a copy of the input") fits the first reading but does not
  prove it. The dataset (`KwaiVGI/MultiCamVideo-Dataset`) is a download; ask Hans before fetching even its camera
  files.

## T1c — how PersistBench scores a clip (one page; 28 Nov 2026)
Read at the pinned PersistBench commit `c888e25` (`extern/PersistBench/src/persistbench`). `vmem.metrics.pipeline`
only builds argv for PersistBench's `infer` (our clip replayed by `vmem.metrics.replay`), `evaluate` and
`aggregate`; it changes no scoring logic.

**Hidden and visible frames** (`engine.py:161-171`): from the case's `view_0_visibility` (input-view labels 0, 0.5
or 1), sampled to the 81 model frames (`uniform_sample_indices`). **invisible = label < 0.3, visible = label >
0.7**, frame by frame. Frames labelled 0.5 count as neither. All three metrics average only over frames from
`track_start_frame_idx` on, which is the first visible frame (`metrics/persist_bench.py:83`).
- Difference from hans_e1: Phase 4 and `data/cases/README.md` define the hidden window as the frames AFTER the
  last frame with label >= 0.3. The scorer instead uses every frame with label < 0.3, including frames before the
  object first left view, and frames where it left and came back. The two agree only when the object leaves once
  and stays out.

**How the generated object is found** (`metrics/persist_bench.py:98-198`). GT = the reference-view masks. At the
first visible frame, DINOv3 features of the GT object's box (10% margin) are matched (FFT) over the whole generated
frame. The GT mask is pasted at the best match, and SAM2 tracks it forward through the generated clip. So the track
starts wherever the generated frame looks most like the GT object, even when that is in the wrong place.

**The three metrics** (per frame, then mean over the visible or invisible frames, NaN-aware):
| metric | per-frame value | position | presence | missing track (empty generated mask) |
|---|---|---|---|---|
| motion continuity (`scores/motion_continuity.py`) | exp(-‖GT centroid − generated centroid‖ / √(mean GT mask area)) | **yes**: the only thing it scores | no | frame **skipped** (NaN), not 0; all hidden frames empty -> `invisible = None` |
| object permanence (`scores/object_permanence.py`) | min(tracked mask non-empty, VLM says "same object visible") | **no** (the VLM compares a crop of the GT at the same frame with a crop at the generated mask, wherever it is) | **yes** | frame = **0** (empty mask -> "not visible", no VLM call) |
| appearance preservation (`scores/appearance_preservation.py`) | cosine of DINOv2 masked global features, GT crop vs generated crop | no | no | frame skipped (NaN) |

- Permanence's VLM is asked on 16 sampled frames from the track start (plus the first and last); labels between two
  equal labels are copied, and transition intervals are refined with more calls (`object_permanence.py:275-410`,
  `655-687`). The judge also needs the GT mask non-empty at that frame.
- Consequences for our readings: (1) motion continuity's `invisible = None` means "no generated mask in any hidden
  frame", which Phase 3/6 counted as 0; a clip that keeps the object in only some hidden frames is scored on those
  frames alone, so it can score high while the object is missing in the rest. (2) Permanence ignores where the object
  is, so a misplaced but present object passes; this is why tower.py's "in place" and motion continuity move
  together and permanence does not (hans_e1 Phase 4 part A vs its secondary). (3) Because the track starts at the
  best DINO match, an object that ReCamMaster draws in the wrong place at the first visible frame is still tracked;
  motion continuity then penalises the offset from frame `track_start` on.
- Aggregation (`aggregation.py:26-55`) checks that each saved scalar equals the mean of its per-frame values over
  the masked frames, None when there are none; vmem's `results.load_run` turns None into NaN.
- T1a (28 Nov 2026): prepared outside the tree, waiting for Hans (see the T1a section above). No commit.
- T1b, T1c (28 Nov 2026): notes above. `1a2635b`. (ReCamMaster submodule fetched at its pin `fcf98bc`, read only.)
- T2 (28 Nov 2026): E2-G2 registered `0333580`; kit (`g2_common/ingest/features/sheets/read.py`, 4 synthetic tests)
  `036d76b`. Waiting on Guangzhao's folder.
- T3 (28 Nov 2026): measure checked on vwTFM, 4AEMa, s14H0wow6WU, 2CSiJw4a0-Y (mwKhOKCFnDA has a border frame-0
  mask); computed for 945 static cases (0 errors, 48 s); E2-R registered with code `fda6f2d`; run -> rotation not
  established, interaction not established, two-sided depth term raises loss (+1.14 [+0.12, +2.08]), three-way not
  established. Result commit: see the next line.
- T3 result commit: `64d2e26`.
- T4 (28 Nov 2026): E2-S prepared, NOT run (no draw, no clip): `drafts/E2-S.md`, `scripts/draw_e2s.py` (count-only run
  done, no generator), `e2s/` configs, `e2s_prepare.py`, `e2s_read.py`, `e2s_runpod.sh` (copy of p6_runpod.sh),
  `e2s_runpod.md`; power rerun at alpha 0.025 from Phase 6's differences (exploratory). Smaller alternative
  `drafts/E2-C.md` (pool counted). WAITING for Hans: pick one, register it, approve the spend (~$54 or ~$20).
