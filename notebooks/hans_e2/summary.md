# Where ReCamMaster loses objects that leave the view: summary of hans_e1 and hans_e2 (Hans, 28 Nov 2026)

We tested why ReCamMaster loses objects that leave the input view, using PersistBench's three metrics: object
permanence (is the object there, judged by a VLM), motion continuity (is it where it should be) and appearance
preservation. Every test below was pre-registered in `notebooks/hans_e1/PREREG.md` or `notebooks/hans_e2/PREREG.md`
before its outcome was read, unless it is marked exploratory. Two scorer tiers are kept apart and never compared:
**tier B** is Guangzhao's archive scores (judge `Qwen/Qwen3.8-27B`, one clip per case); **tier A** is our own clips
scored with `qwen3vl-8b-local`. "Hidden frames" are the frames where the object is out of the input view. On the
archive, PersistBench's definition (input label < 0.3) and ours (after the last frame with label >= 0.3) pick the
same frames in all 945 static cases.
<!-- source: hans_e1/PREREG.md, Phase 4 — Amendments, 28 Nov 2026 bullet ("0 of the 625 part A/B cases differ (0 frames), and 0 of all 945 static cases"), commit 45e4509 -->

## 1. The size of the camera move, more than memory, decides whether the object is lost

Across the archive, ReCamMaster's hidden-frame permanence falls as the requested camera path gets longer. For GEN3C,
given the same cameras, it barely changes. In static scenes the share of cases where ReCamMaster kept the hidden
object fell from 0.903 in the shortest path quartile to 0.309 in the longest (GEN3C: 0.857 to 0.814).
<!-- source: hans_e1/archive_check_summary.txt (commit 661a227): "rcm_inv all -0.449 ... static -0.472"; "gen3c_inv all +0.006"; static quartile table rcm_success 0.903 / 0.309, gen3c_success 0.857 / 0.814 -->
- **Archive check** (exploratory, tier B, 1,903 cases): Spearman of path with hidden permanence -0.449 (static
  -0.472); GEN3C +0.006.
- **Phase 4, registered** (tier B, 625 static cases, 256 videos): rho(path, hidden permanence) = -0.506. In the
  multivariable fit (exploratory) log path carries +2.69 [2.13, 3.50] log-odds of loss, and forward moves +1.08
  [0.66, 1.57]. GEN3C's permanence barely follows path (rho -0.019). Registered at `a780aa7`, result `31f4421`.
  <!-- source: hans_e1/PREREG.md "Phase 4 — result (25 Nov 2026)": part A table primary row rho(path, Y) -0.506, n 625 (256); part F "log path +2.69 [2.13, 3.50], forward +1.08 [0.66, 1.57]"; part E "GEN3C's permanence barely follows path (rho -0.019 ...)" -->
- **E2-R, registered** (tier B, 581 cases): log path +2.93 [+1.92, +4.19], with rotation and off-centre angle held
  fixed. Registered at `fda6f2d`, result `64d2e26`.
  <!-- source: hans_e2/PREREG.md "E2-R — result (28 Nov 2026)": "Log path +2.93 [+1.92, +4.19]" -->
- **Many "lost" clips are camera failures.** When we regenerated clips and checked them by eye, the generated view
  often did not follow the requested camera. In Steps 4, 5 and 5b (three static archive "failures", 3 seeds each at
  scale 1.0, plus Step 4's 3 seeds at x0.1794; 12 clips, eye calls, not blind), 7 clips were camera failures, 4 kept
  the object and only one (VmhpQ seed 2, borderline) lost it with the camera roughly following.
  <!-- source: hans_e1/PREREG.md Step 4 result ("Camera follows and tree kept: 1.0·s2, 0.1794·s2. Camera failure: 1.0·s0, 1.0·s1, 0.1794·s0, 0.1794·s1"; "No seed lost the tree while the camera followed"); Step 5 result ("s0 camera failure", "s1 camera failure", "s2 lost, borderline"); Step 5b result ("s0 camera failure", "s1 kept, s2 kept"; "VmhpQ s2 is the only clip lost with the camera roughly following"). Counts 4+2+1 = 7 camera failures, 2+2 = 4 kept, 1 lost -->
- In Phase 3, 36 of 48 plain clips were camera failures by tower.py's label, and the gain from Time-to-Move came
  mostly from better camera following (clips kept 9 -> 18). tower.py's "camera failure" (not in place, and overlap
  with the requested position < 0.3 while the object is visible) also catches clips that are only off because
  ReCamMaster copies the input's first frame: Phase 3's cases were not filtered by start overlap, and about half of
  the archive cases start with overlap < 0.3.
  <!-- source: hans_e1/PREREG.md Phase 3 registration, secondary outcomes ("camera failure (not in place and iou_visible < 0.3 ...)"); E2 diagnostic ("Frame 0 is a copy of the input, not the requested view"; "Where the requested first view puts the object elsewhere, the clip is off position from frame 0"); Start check result ("50.9% of cases have start_overlap < 0.3"); Phase 3 case rules name no start_overlap filter -->
  <!-- source: hans_e1/PREREG.md "Time-to-Move Phase 3 — result": camera-follow table, x1.0 label "camera failure | 36"; "Kept clips 9 -> 18; most of the gain is camera following." -->
- **No single camera scale fixes it** (registered screens E2 and E2C, step-10 previews, tower.py proxy). In E2C,
  x0.1794 put 8/24 failure clip-seeds in place against 4/24 for x1.0 (it needed +6), and harmed kept cases (5/12 vs
  8/12). Exploratory: it fixed long forward moves (0/8 -> 6/8) and broke backward 10-25 ones (3/4 -> 0/4). E2C
  registered at `c4664ec`, result `16a61f6`.
  <!-- source: hans_e1/PREREG.md "E2C — result (17 Nov 2026)" and its exploratory cell list ("0/8 → 6/8", "3/4 → 0/4") -->

Reading: ReCamMaster's losses follow the absolute size of the requested move, as if large moves break the scene,
rather than a fading memory of the object. (Whether the pose units are metres, and so how they relate to
ReCamMaster's training range, is not known.)
<!-- source: hans_e1/PREREG.md "E2 amendment (16 Nov 2026)": "prereg/E0C.md says PersistBench translations are not metres ... a positive result supports a length threshold but not the link to ReCamMaster's 10 m training range" --> This is suggestive only: the
archive is observational.

**Figure:** `notebooks/hans_e2/figures/fig1_path_quartiles.png` (made from `archive_check_summary.txt`).

## 2. A fixed implied depth of about 15 units predicts where the object ends up, but not whether it is there

Hypothesis H1 (from the E3T pilot): ReCamMaster places objects as if they sat about 15 pose units away, whatever
their true depth. Phase 4 turned this into M(15), the angle by which an object at 15 units would be misplaced.
- **Permanence: FAIL** (registered primary, tier B, 625 cases). M(15) does not beat path: G = -0.034, video bootstrap
  95% [-0.129, +0.063]. All five cohorts fail.
- **Position: PASS** (registered secondary, hidden motion continuity). G = +0.132 [+0.034, +0.226] with no track
  counted as 0 (n 625), and +0.285 [+0.194, +0.383] with no-track cases excluded (n 522). In that second cohort the
  path alone hardly predicts position (rho -0.043) while M(15) does (rho -0.328).
  <!-- source: hans_e1/PREREG.md "Phase 4 — result": part A table primary row "G -0.034 [-0.129, +0.063]"; "Registered secondary outcome ... G +0.132 [+0.034, +0.226]; (ii) no track excluded (n 522; 103 without a track): rho(path) -0.043, rho(M15) -0.328, G +0.285 [+0.194, +0.383]" -->
- **GEN3C control, registered secondary (part E):** G_RCM - G_GEN3C = -0.123 [-0.244, -0.010], the opposite of the
  predicted direction. M(15) gains relatively more over path for GEN3C, whose permanence hardly depends on the
  camera, so this control does not single out ReCamMaster.
  <!-- source: hans_e1/PREREG.md "Phase 4 — result", Part E: "G_RCM - G_GEN3C = **-0.123 [-0.244, -0.010]**, the opposite of the predicted direction"; Reading: "M(15) gains relatively more over path for GEN3C, whose permanence hardly depends on the camera at all" -->
- Exploratory: among assumed depths, D = 15 fits best (rho(M(D), Y) -0.471 at D = 15).
- **G1, the registered geometry check on step-10 previews, was NOT COMPUTABLE**: the near tree touches the top and
  bottom edges in every frame and the dam leaves the frame, so too few frames passed the edge rule. In an exploratory
  horizontal-only variant chosen after the frame counts were seen, a sideways offset of 4 moved the far dam more
  than the near tree (ratio 1.88), the opposite of correct geometry; but the dam's counted frames are 20-36 while the
  trees' run to 52-80, so the two sides of the ratio cover different frames.
  <!-- source: hans_e1/PREREG.md Phase 4 part F "15 -0.471"; "Phase 4 — G1 result": "G1 primary (registered): NOT COMPUTABLE", "The near tree (a tall Christmas tree) touches the top and bottom edges in every frame ... and the dam touches the edge from frame 12 at side4"; exploratory variant "side4 1.88"; caveat "the dam's counted frames are 20-36 only ..., the trees' run to 52-80" -->
- **Independent support (Jiwon, E3O):** in her attention analysis ReCamMaster does not move points by their depth,
  its attention shift implies one depth of about 20-55 units, and a linear probe finds no readable depth.
  <!-- source: Jiwon's E3O pages on claude.ai, as summarised in the hans_e2 hand-over of 28 Nov 2026; NOT in this repo and not checked here: confirm the numbers with Jiwon before the report -->
- **Near objects fail at shorter travel; far-side failure is not established.** Phase 4 part C (exploratory,
  forward): T50 = 10.2 [7.5, inf] at Z = 5, 23.7 [19.4, 28.1] at Z = 50. Part D (exploratory) put the lowest loss near
  Z = 46 at the median path, a U-shape in the point estimate only, not established; this pattern was seen before E2-R
  was registered. In E2-R (registered, tier B, 360 cases with a reliable depth) the distance of an object's depth
  from 15, |log depth0 - log 15|, raises loss: +1.14 [+0.12, +2.08], lower bound close to 0. Split into its two sides
  (EXPLORATORY, after E2-R's result, `explore/e2r_nearfar.txt`), the near side raises loss (+3.05 [+1.33, +4.69],
  depth0 < 15, n 143) and the far side is not established (+0.78 [-0.20, +1.64], n 217).
  <!-- source: hans_e1/PREREG.md Phase 4 part C table (Z 5: "10.2 [7.5, inf]"; Z 50: "23.7 [19.4, 28.1]"); Part D "loss lowest near Z = 46 at the median path (U-shape in the point estimate, not established)"; hans_e2/PREREG.md E2-R registration lists "part D's U-shape with lowest loss near Z = 46" among outcomes already seen; "E2-R — result": "|log depth0 - log 15|: +1.14 [+0.12, +2.08]", "n 360, 90 lost"; hans_e2/explore/e2r_nearfar.txt: "depth0 < 15: 143, > 15: 217", "near ...: +3.05 [+1.33, +4.69]", "far ...: +0.78 [-0.20, +1.64]" -->

Reading: the model seems to place objects with one built-in depth. That predicts the object's position well, but the
benchmark's permanence judge mostly checks whether the object is present, and presence follows the camera path.

**Figure:** `notebooks/hans_e1/p4/analysis/fig_rho_D_curve.png` (rho of M(D) with permanence across assumed depths).

## 3. Time-to-Move guidance helps hidden-frame position but costs visible frames; 15/Z scaling was not confirmed

- **Phase 3, registered** (tier A, 24 new static cases x 2 seeds): Time-to-Move raised hidden motion continuity by
  +0.124, 95% bootstrap [-0.006, +0.247], 13 up / 3 down / 8 tied, one-sided Wilcoxon p = 0.0193 (confirmed by the
  registered rule). The interval of the mean includes 0, so the direction is consistent but the size uncertain. But
  visible appearance fell by -0.060 against a -0.05 guardrail. Registered verdict: "helps hidden frames, harms
  visible ones". Registered at `a1c0dde`, result `4767493`.
  <!-- source: hans_e1/PREREG.md "Time-to-Move Phase 3 — result (25 Nov 2026)": "mean +0.124, 95% bootstrap [-0.006, +0.247], 13 up / 3 down / 8 tied of 24; one-sided Wilcoxon p = 0.0193"; "visible appearance preservation -0.060 FAIL"; note "The bootstrap interval of the mean touches 0 while the Wilcoxon test passes (direction consistent, size uncertain)" -->
- **Phase 6, registered** (tier A, 20 fresh static cases, 1 seed): masked-start Time-to-Move with the camera scaled
  by 15 / Z_input. Hidden motion continuity +0.074 [-0.075, +0.226], 12 up / 7 down / 1 tied, p = 0.1868: **not
  confirmed**. Visible permanence fell by -0.055 (guardrail failed). Registered at `f3a18e4`, result `a03d0d6`.
  <!-- source: hans_e1/PREREG.md "Phase 6 — result (27 Nov 2026)" verdict block: "mean +0.074, 95% bootstrap [-0.075, +0.226], n = 20 cases, 12 up / 7 down / 1 tied; one-sided Wilcoxon p = 0.1868"; "object_permanence_visible: mean difference -0.055 ... FAIL" -->
- Exploratory, after the result: where the scale shrank the camera (factor < 1, 11 cases) the difference was +0.185;
  where it enlarged it (9 cases), -0.060.
  <!-- source: hans_e1/PREREG.md "Phase 6 — result", exploratory bullet: "shrunk (factor < 1, 11 cases) +0.185; enlarged (> 1, 9 cases) -0.060" -->
- **Exploratory, Phase 3 split by Z_input** (28 Nov 2026, `notebooks/hans_e2/explore/p3_zsplit.txt`). Phase 3's
  arm had no camera scale, so it can tell whether Phase 6's split is about depth or about shrinking. For Time-to-Move
  alone the point estimates for hidden motion continuity are positive on both sides: +0.090 [-0.111, +0.280] for
  Z_input <= 15 (n 11) and +0.154 [-0.008, +0.313] for Z_input > 15 (n 13); both intervals include 0 and overlap. Its visible-appearance cost sat mostly in the
  near cases: -0.094 [-0.175, -0.018] for Z_input <= 15 against -0.030 [-0.071, +0.007] for Z_input > 15. This
  suggests that Phase 6's poor result on the enlarged side may come from enlarging the camera rather than from depth.
  The comparison is weak: the groups are small, the split was chosen after the results, and Phase 3 and Phase 6
  differ in cases, in the arm (Phase 3 had neither masked start nor the scale) and, as PREREG records, in GPU; the judge
  was served the same way (bf16 on an A100) in both.
  <!-- source: hans_e2/explore/p3_zsplit.txt, "all Phase 3 cases" block: Z <= 15 motion_continuity_invisible n 11 +0.090 [-0.111, +0.280]; Z > 15 n 13 +0.154 [-0.008, +0.313]; appearance_preservation_visible Z <= 15 -0.094 [-0.175, -0.018], Z > 15 -0.030 [-0.071, +0.007]; hans_e1/PREREG.md Phase 6 result: "Phase 6's arm differs from Phase 3's ttm_3_7 in both masked start and the 15/Z scale (and in cases and GPU)"; Phase 6 amendment 27 Nov: judge "served by vLLM on the same A100 exactly as in Phase 3 (... bf16, no quantization ...)"; Phase 3 result "A100 80GB on RunPod"; Phase 6 result "RunPod A100 80GB PCIe" -->

Reading: guidance from a depth-based warp of the input moves the object closer to where it should be, mostly because
the camera follows better, but it degrades what is visible. Scaling the camera to the object's depth did not add a
confirmed gain.

**Figure:** the Phase 6 mask sheets of one case before and after guidance (not committed: dataset frames),
`~/e3m_results/p6/pod/p6/checks/sheets/p6_x1.0_People_Blogs_8FRv30Ucdvw_0000003_obj_0001_s0.png` and
`.../p6_ttm_masked_scale_People_Blogs_8FRv30Ucdvw_0000003_obj_0001_s0.png`. tower.py labels this pair camera failure
-> kept. One illustrative case, chosen by label, not by score.

## 4. Rotation: the input camera's turn is not supported; a strongly turning requested camera raises loss for both models

The 11/22 task asked whether the object's motion caused by rotation adds to the distance limit. E2-R measured the
rotation-induced motion of the object across the INPUT view (the input camera turning), from the input only (input
masks and cameras), then fitted Phase 4's model. The REQUESTED camera's own turn was tested separately in E2-RT
(below); Phase 4's start-turn term (the requested turn at frame 0 only) was about 0: -0.007 [-0.048, +0.029] per
degree.
<!-- source: hans_e1/PREREG.md Phase 4 part F: "start turn -0.007 [-0.048, +0.029]"; Phase 4 "Buckets": "has_drastic_rotation: max_target_turn_deg > 30" (descriptive, no outcome test); hans_e2/PREREG.md E2-R registration "Measure" -->
- **Registered primary** (tier B, 581 cases, 244 videos, 155 lost): rotation per 10 degrees at the median path -0.40
  [-1.24, +0.27], not established; path x rotation -0.11 [-1.34, +1.50], not established. GEN3C (negative control)
  +0.49 [-0.18, +1.11]. Hidden motion continuity: not established either way.
- **Three-way (11/22)**: not established. Each variable is cut at its median within the 360 reliable-depth cases
  (registered): path 11.00, rotation-induced motion 7.50 degrees, depth0 20.79 pose units, so "high depth" means
  depth0 > 20.79 and no object in a high-depth cell is nearer than 15. The highest-loss cell is high path, LOW
  rotation, high depth: 0.56 (n 55) against 0.44 (n 73) when all three are high. This does not contradict "near
  objects fail sooner": that claim is about loss at the same path, whereas this cell holds the longest paths of all
  eight (median 24.58, against 16.22 for high-high-high), because path and depth move together in the archive
  (Spearman +0.62).
  <!-- source: hans_e2/PREREG.md E2-R registration ("split path, in_rot_mean_deg and the depth term at their medians within that subset"); hans_e2/explore/e2r_cells.txt: "path 11.00, in_rot_mean_deg 7.50, depth0 20.79", "Spearman(path, depth0) +0.62", HLH path_median 24.58, HHH 16.22, share_depth0_below_15 0.00 in every H-depth cell -->
  <!-- source: hans_e2/PREREG.md "E2-R — result (28 Nov 2026)": "b3 = -0.40 [-1.24, +0.27]", "b5 = -0.11 [-1.34, +1.50]", "GEN3C control: b3 = +0.49 [-0.18, +1.11]", "depth0 form HHH 0.44 (n 73) vs HLH ... 0.56 (n 55)"; also t3/e2r_results.md -->

- **E2-RT, registered** (tier B, 625 cases, 256 videos, 165 lost; registered at `332ebc1`): the requested camera's
  maximum turn raises loss at the same path and direction, +0.192 [+0.102, +0.282] per 10 degrees (has_drastic_rotation,
  > 30 degrees: +0.920 [+0.334, +1.511]), and lowers hidden motion continuity; but GEN3C's loss rises with it too
  (+0.144 [+0.074, +0.209]), so the effect is not specific to ReCamMaster.
  <!-- source: hans_e2/PREREG.md "E2-RT — result (28 Nov 2026)": "625 cases, 256 videos, 165 lost", "turn10 +0.192 [+0.102, +0.282]", "(a) has_drastic_rotation (> 30 degrees): +0.920 [+0.334, +1.511]", "(c) GEN3C: the turn raises its loss too, +0.144 [+0.074, +0.209]"; registration commit 332ebc1 -->

Reading: on the archive, the input camera's turning does not explain losses beyond path and depth. A requested
camera that turns a lot does go with more loss, but for both models alike, unlike path.

**Figure:** `notebooks/hans_e2/figures/fig4_e2r_cells.png` (made from `t3/e2r_results.json`).

## Limits

- Archive analyses (findings 1, 2 and 4) are observational and use one VLM judge and one clip per case (tier B);
  path, depth and turn move together, so these are associations.
- Our own generation tests are small (20-24 cases) and partly single-seed (Phase 6). Tier A's judge is lenient on
  permanence, so permanence is a secondary outcome there.
- Several readings are exploratory and were chosen after a result: the Phase 6 factor split, the Phase 3 Z split, the
  rho(D) curve and G1's horizontal-only variant.
- Step-10 previews (E2, E2C, Phase 2, Phase 5, G1) show position only. Eye calls were not blind.
- No human check of the VLM's permanence calls has been made yet (G2, below).
- tower.py (SAM2 tracking of the object) is our proxy for PersistBench's position metric in the screens; in Phase 6
  it tracked the primary well (Spearman +0.889 per clip, +0.848 for the per-case change; exploratory), but it is not
  the metric. Its "camera failure" label also catches frame-0 copies of the input (finding 1).
  <!-- source: hans_e1/p6/explore/README.md: "Spearman(tower iou_hidden, MC_inv) = **+0.889**", "Spearman(d iou_hidden, d MC_inv) = **+0.848**" -->
- Guangzhao's tier-B scores come from his own runs, with his prompts and seeds; our regenerated clips used our own
  captions, so archive "failures" may not reproduce (Steps 4, 5, 5b).
- Phase 4's depth and M(D) use the reference-mask centroid, which is not a fixed 3D point.
- The tier-A judge is an 8B model.
  <!-- source: hans_e1/PREREG.md E2C limits ("The failure/kept roles come from Guangzhao's runs (other prompts)"); Phase 4 Depth ("Limitation: a mask centroid is not a fixed 3D point"); Phase 3 limits ("Tier A judge (8B), lenient on permanence") -->
- A score file was briefly committed in hans_e1 (fixed going forward at `0b34ee3`; git history not rewritten).

## Planned, not run

- **E2-S2** (masked-start Time-to-Move with the camera shrunk only where Z_input > 15, vs x1.0; 40 cases = 32 with
  Z_input > 15 + 8 with Z_input <= 15, 80 clips): drafted only, never registered, **not run: no compute budget**
  before the report. Draft: `drafts/E2-S.md`.
  <!-- source: hans_e2/drafts/E2-S.md, "Variant E2-S2": "Clips: 32 + 8 cases x 2 arms = 80"; E2-S is not in PREREG.md (draft only) -->
- **E2-C** (x0.1794 for long forward moves only): drafted, not run.
- **H3** (does block 18 carry placement, against H2's blocks 9-14): drafted (`drafts/E2-H3.md`), no run.
- **Camera-matrix demo** (generate at a small, in-distribution scale, then warp to the requested camera): design only
  (`notes.md`, T5).
- **G2** (blind human labels of Guangzhao's full-step clips; registered as E2-G2): the kit is ready and tested. If no
  labels exist by the report, Phase 4's G2 is reported as "permanence cross-check unavailable".
