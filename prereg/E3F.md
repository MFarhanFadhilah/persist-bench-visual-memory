# E3F - can attention changes fix the former lost case? (DRAFT: commit before the first clip)

**Cases.** People_Blogs_4AEMa_Zt4_4_0000007_obj_0000 (kept), Film_Animation_vwTFMeeFads_0000017_obj_0003
(former lost). Same media, captions (`caption_final`), seed 0, 50 steps, CFG 5 as E3M.

**Background.** E3M (docs/e3m_notes.md): the former lost output turns away from the requested view in its first
latent frames, while both cameras are still, and loses the tower before the hidden frames: a camera-following
failure, not a memory failure. The layout is set by step 10. Kept's early blocks (0-8) anchor each region to its
own spot in the first input frames; lost's follow the frame's own moment.

## Phase 1 - is the drift the model's? (configs/e3f_check.yaml)

- H1a: seed 0 reproduces E3M's lost clip exactly (determinism check).
- H1b: the drift survives seeds 1 and 2.
- H1c: the drift survives the other camera convention (camera_reference blank).

**Decision.** If seed 0 does not reproduce E3M, stop and find out why. If the drift disappears under the other
convention, it is our input, not the model: record it, do not run phase 2 on this case, and move to an E3S
candidate. If it disappears at seeds 1-2, the case is seed-sensitive: phase 2 effects must beat that spread.

## Phase 2 - steering (configs/e3f_steer.yaml), only if phase 1 says the drift is the model's

Conditions: zero_camera at blocks 0-8, steps 0-10 (diagnostic); scale_source_attention x2 and x0.5 at blocks 0-8,
steps 0-10; x2 at blocks 15-25, all steps. Input-view information only (AGENTS.md rule 12).

**Primary outcome (lost case).** Generated camera rotation at the last frame, from
`scripts/camera_follow_check.py` (requested camera ~3 deg, input ~55 deg; E3M lost output: TODO fill in from the
check). "Fixed" = within the estimator's own error of the requested camera.
**Secondary.** Overlap of the SAM2-tracked object with the requested position in hidden frames (E3M: 0);
PSNR/SSIM of the kept case against E3M's kept clip (do no harm: tracked object size >= 90% of baseline, object
still inside its requested position in every hidden frame).
**Decision rule.** A condition counts only if it moves the lost case's camera toward the requested one by more
than the phase-1 seed spread AND passes do-no-harm on the kept case. Two cases, one seed: descriptive; a positive
result is a hypothesis for more cases, not a fix.

## Amendments
