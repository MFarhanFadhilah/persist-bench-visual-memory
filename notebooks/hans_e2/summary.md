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
  often did not follow the requested camera. In Phase 3, 36 of 48 plain clips were camera failures by tower.py's
  label, and the gain from Time-to-Move came mostly from better camera following (clips kept 9 -> 18).
  <!-- source: hans_e1/PREREG.md "Time-to-Move Phase 3 — result": camera-follow table, x1.0 label "camera failure | 36"; "Kept clips 9 -> 18; most of the gain is camera following." -->
- **No single camera scale fixes it** (registered screens E2 and E2C, step-10 previews, tower.py proxy). In E2C,
  x0.1794 put 8/24 failure clip-seeds in place against 4/24 for x1.0 (it needed +6), and harmed kept cases (5/12 vs
  8/12). Exploratory: it fixed long forward moves (0/8 -> 6/8) and broke backward 10-25 ones (3/4 -> 0/4). E2C
  registered at `c4664ec`, result `16a61f6`.
  <!-- source: hans_e1/PREREG.md "E2C — result (17 Nov 2026)" and its exploratory cell list ("0/8 → 6/8", "3/4 → 0/4") -->

Reading: ReCamMaster's losses follow the absolute size of the requested move, as if moves beyond its training range
break the scene, rather than a fading memory of the object. This is suggestive only: the
archive is observational.

**Figure:** `notebooks/hans_e2/figures/fig1_path_quartiles.png` (made from `archive_check_summary.txt`).

## 2. A fixed implied depth of about 15 units predicts where the object ends up, but not whether it is there

Hypothesis H1 (from the E3T pilot): ReCamMaster places objects as if they sat about 15 pose units away, whatever
their true depth. Phase 4 turned this into M(15), the angle by which an object at 15 units would be misplaced.
- **Permanence: FAIL** (registered primary, tier B, 625 cases). M(15) does not beat path: G = -0.034, video bootstrap
  95% [-0.129, +0.063]. All five cohorts fail.
- **Position: PASS** (registered secondary, hidden motion continuity). G = +0.132 [+0.034, +0.226] with no track
  counted as 0 (n 625), and +0.285 [+0.194, +0.383] with no-track cases excluded (n 522).
  <!-- source: hans_e1/PREREG.md "Phase 4 — result": part A table primary row "G -0.034 [-0.129, +0.063]"; "Registered secondary outcome ... G +0.132 [+0.034, +0.226]; (ii) ... (n 522 ...) G +0.285 [+0.194, +0.383]" -->
- Exploratory: among assumed depths, D = 15 fits best (rho(M(D), Y) -0.471 at D = 15). In the step-10 offset
  previews (G1), a sideways offset of 4 moved the far dam more than the near tree (ratio 1.88), the opposite of
  correct geometry.
  <!-- source: hans_e1/PREREG.md Phase 4 part F "15 -0.471"; "Phase 4 — G1 result" exploratory variant "side4 1.88" -->
- **H1 should be two-sided.** Near objects fail at shorter travel (Phase 4 part C, exploratory, forward: T50 = 10.2
  [7.5, inf] at Z = 5, 23.7 [19.4, 28.1] at Z = 50). In E2-R (registered, tier B, 360 cases with a reliable depth),
  the distance of an object's depth from 15, |log depth0 - log 15|, raises loss: +1.14 [+0.12, +2.08]. The lower
  bound is close to 0.
  <!-- source: hans_e1/PREREG.md Phase 4 part C table (Z 5: "10.2 [7.5, inf]"; Z 50: "23.7 [19.4, 28.1]"); hans_e2/PREREG.md "E2-R — result": "|log depth0 - log 15|: +1.14 [+0.12, +2.08]", "n 360, 90 lost" -->

Reading: the model seems to place objects with one built-in depth. That predicts the object's position well, but the
benchmark's permanence judge mostly checks whether the object is present, and presence follows the camera path.

**Figure:** `notebooks/hans_e1/p4/analysis/fig_rho_D_curve.png` (rho of M(D) with permanence across assumed depths).

## 3. Time-to-Move guidance helps hidden-frame position but costs visible frames; 15/Z scaling was not confirmed

- **Phase 3, registered** (tier A, 24 new static cases x 2 seeds): Time-to-Move raised hidden motion continuity by
  +0.124, 95% bootstrap [-0.006, +0.247], 13 up / 3 down / 8 tied, one-sided Wilcoxon p = 0.0193 (confirmed). But
  visible appearance fell by -0.060 against a -0.05 guardrail. Registered verdict: "helps hidden frames, harms
  visible ones". Registered at `a1c0dde`, result `4767493`.
  <!-- source: hans_e1/PREREG.md "Time-to-Move Phase 3 — result (25 Nov 2026)": "mean +0.124, 95% bootstrap [-0.006, +0.247], 13 up / 3 down / 8 tied of 24; one-sided Wilcoxon p = 0.0193"; "visible appearance preservation -0.060 FAIL" -->
- **Phase 6, registered** (tier A, 20 fresh static cases, 1 seed): masked-start Time-to-Move with the camera scaled
  by 15 / Z_input. Hidden motion continuity +0.074 [-0.075, +0.226], 12 up / 7 down / 1 tied, p = 0.1868: **not
  confirmed**. Visible permanence fell by -0.055 (guardrail failed). Registered at `f3a18e4`, result `a03d0d6`.
  <!-- source: hans_e1/PREREG.md "Phase 6 — result (27 Nov 2026)" verdict block: "mean +0.074, 95% bootstrap [-0.075, +0.226], n = 20 cases, 12 up / 7 down / 1 tied; one-sided Wilcoxon p = 0.1868"; "object_permanence_visible: mean difference -0.055 ... FAIL" -->
- Exploratory, after the result: where the scale shrank the camera (factor < 1, 11 cases) the difference was +0.185;
  where it enlarged it (9 cases), -0.060.
  <!-- source: hans_e1/PREREG.md "Phase 6 — result", exploratory bullet: "shrunk (factor < 1, 11 cases) +0.185; enlarged (> 1, 9 cases) -0.060" -->
- **Exploratory, Phase 3 split by Z_input** (28 Nov 2026, `notebooks/hans_e2/explore/p3_zsplit.txt`). Phase 3's
  arm had no camera scale, so it can tell whether Phase 6's split is about depth or about shrinking. Time-to-Move
  alone raised hidden motion continuity on both sides: +0.090 [-0.111, +0.280] for Z_input <= 15 (n 11) and +0.154
  [-0.008, +0.313] for Z_input > 15 (n 13), with overlapping intervals. Its visible-appearance cost sat mostly in the
  near cases: -0.094 [-0.175, -0.018] for Z_input <= 15 against -0.030 [-0.071, +0.007] for Z_input > 15. So
  guidance alone helped near and far objects alike. This suggests that Phase 6's poor result on the enlarged side
  came from enlarging the camera rather than from depth, but the groups are small and the split was chosen after the
  results.
  <!-- source: hans_e2/explore/p3_zsplit.txt, "all Phase 3 cases" block: Z <= 15 motion_continuity_invisible n 11 +0.090 [-0.111, +0.280]; Z > 15 n 13 +0.154 [-0.008, +0.313]; appearance_preservation_visible Z <= 15 -0.094 [-0.175, -0.018], Z > 15 -0.030 [-0.071, +0.007] -->

Reading: guidance from a depth-based warp of the input moves the object closer to where it should be, mostly because
the camera follows better, but it degrades what is visible. Scaling the camera to the object's depth did not add a
confirmed gain.

**Figure:** the Phase 6 mask sheets of one case before and after guidance (not committed: dataset frames),
`~/e3m_results/p6/pod/p6/checks/sheets/p6_x1.0_People_Blogs_8FRv30Ucdvw_0000003_obj_0001_s0.png` and
`.../p6_ttm_masked_scale_People_Blogs_8FRv30Ucdvw_0000003_obj_0001_s0.png`. tower.py labels this pair camera failure
-> kept. One illustrative case, chosen by label, not by score.

## 4. The rotation axis is not supported

The 11/22 task asked whether the object's motion across the input view, caused by the input camera turning, adds to
the distance limit. E2-R measured it from the input only (input masks and cameras), then fitted Phase 4's model.
- **Registered primary** (tier B, 581 cases, 244 videos, 155 lost): rotation per 10 degrees at the median path -0.40
  [-1.24, +0.27], not established; path x rotation -0.11 [-1.34, +1.50], not established. GEN3C (negative control)
  +0.49 [-0.18, +1.11]. Hidden motion continuity: not established either way.
- **Three-way (11/22)**: not established. The highest-loss cell is high path, LOW rotation, high depth: 0.56 (n 55)
  against 0.44 (n 73) when all three are high.
  <!-- source: hans_e2/PREREG.md "E2-R — result (28 Nov 2026)": "b3 = -0.40 [-1.24, +0.27]", "b5 = -0.11 [-1.34, +1.50]", "GEN3C control: b3 = +0.49 [-0.18, +1.11]", "depth0 form HHH 0.44 (n 73) vs HLH ... 0.56 (n 55)"; also t3/e2r_results.md -->

Reading: on the archive, the input camera's turning does not explain losses beyond path and depth.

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
- A score file was briefly committed in hans_e1 (fixed going forward at `0b34ee3`; git history not rewritten).

## Planned, not run

- **E2-S2** (masked-start Time-to-Move with the camera shrunk only where Z_input > 15, vs x1.0, 40 cases): prepared
  and drafted, **not run: no compute budget** before the report. Drafts: `drafts/E2-S.md`.
- **E2-C** (x0.1794 for long forward moves only): drafted, not run.
- **H3** (does block 18 carry placement, against H2's blocks 9-14): drafted (`drafts/E2-H3.md`), no run.
- **Camera-matrix demo** (generate at a small, in-distribution scale, then warp to the requested camera): design only
  (`notes.md`, T5).
- **G2** (blind human labels of Guangzhao's full-step clips; registered as E2-G2): the kit is ready and tested. If no
  labels exist by the report, Phase 4's G2 is reported as "permanence cross-check unavailable".
