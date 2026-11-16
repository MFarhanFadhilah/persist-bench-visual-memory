# Milestone, sections d and e (circuit analysis): the object as a direction in the residual stream

Numbers come from the E3M run (28 Oct, repo 8863939, ReCamMaster fcf98bc, seed 0, 50 steps, CFG 5).

## d. Method — the object as a direction in the residual stream

Inside ReCamMaster every token carries a 1536-dimensional vector (the residual stream), which each of the
30 blocks reads and updates. We ask whether the model keeps the object as a *direction* in this space after
the object has left the input view.

**Regions.** For every latent frame of the input video and of the generated video, we split the tokens into
the object $o$ (its mask), a near ring (tokens within 2 of the object but not on it) and the background.
During one baseline generation we record, after every block $b$ and at 11 denoising steps $s$, the mean
residual vector of each region.

**Object direction.** From the input video only, over the frames where the input shows $o$:
$$u^{s,b} = \bar r^{s,b}\big(O_{\text{in}}\big) - \bar r^{s,b}\big(B_{\text{in}}\big),$$
the size-weighted mean of the object regions minus that of the background regions.

**Strength in a generated frame.** For generated frame $t$,
$$\pi^{s,b}_t = \frac{\big(\bar r^{s,b}_{O_{\text{gen}}(t)} - \bar r^{s,b}_{B_{\text{gen}}(t)}\big)^{\top} u^{s,b}}{\lVert u^{s,b}\rVert^{2}},$$
the share of the input's own object-minus-background contrast that the generated region carries
(0: none; 1: as much as the input). We report it separately on the visible segment $V$ and on the invisible
segment $I$.

**Concentration.** The participation ratio
$$\operatorname{PR}(u) = \frac{\left(\sum_i u_i^2\right)^2}{\sum_i u_i^4}$$
counts how many of the 1536 channels effectively hold $u$; a random direction gives about 512.

**Controls.** (1) Random directions of the same norm, projected the same way. (2) The near-ring direction,
built like $u$ from the near ring instead of the object: it tells whether an effect is specific to the
object or common to any object-versus-background contrast. (3) *Planned, not yet run:* a random region
of the invisible frames, of the object's size and away from it, scored with the same $u$ and the same
formula. If its $\pi$ is near 0, $u$ is specific to the object and to where it should be; if it is also
high, regions in general stand out from the background mean along $u$, and $u$ may be a generic
foreground or salience direction. E3M kept only region means, so this control needs a new logged run.

**Planned intervention.** At blocks 12–23, remove $u$ from every invisible-frame token,
$$x \leftarrow x - \frac{x^{\top} u}{\lVert u\rVert^{2}}\, u,$$
with $u$ recomputed at each step and block from the input tokens and the input mask, so that only
input-view information is used (section c). Controls: a random direction of equal norm and the near-ring
direction. If $u$ is what carries the object, the object should weaken or disappear in $I$ while $V$ stays
close to the baseline (scored with Perm on $V$ and $I$).

## e. Preliminary results — the object direction

One remembered static case (People_Blogs_4AEMa_Zt4_4_0000007_obj_0000, invisible latent frames 16–20).

1. **The object direction is present after the object leaves the view.** At step 10, the invisible frames
   carry 0.22–0.48 of the input's own contrast along $u$ in blocks 8–23, with the peak (0.48) at the
   output of block 17, and 0.19–0.28 in blocks 24–29. Random directions stay near 0 (within ±0.04 at
   step 10, ±0.09 over all blocks and steps). The generated frames where the input still shows the object
   carry 0.26–0.43 in blocks 10–29 (Figure 1).

   ![Figure 1](figs/fig1_object_direction_by_block.png)

   *Figure 1. Strength $\pi$ of the object direction in the generated video, by block, step 10, remembered
   case. Blue: invisible frames 16–20; green: frames where the input still shows the object; orange: the
   near ring of the invisible frames; grey: a random direction.*

2. **The direction is concentrated.** $u$ is held by 5–140 effective channels out of 1536, depending on
   block and step, against about 512 for a random direction (Figure 2).

   ![Figure 2](figs/fig2_participation_ratio.png)

   *Figure 2. Participation ratio of $u$ by block at steps 0, 10 and 30 (log scale); dashed line: a random
   direction.*

3. **Not everything about it is object-specific.** The near ring around the invisible object carries the
   same direction and peaks at the same block (0.41 at block 17; Figure 1). With the object direction and
   the near-ring direction fixed at step 10, their cosine with the invisible
   frames' contrast rises and then falls over the denoising steps with the same shape, while random
   directions stay within ±0.035 (Figure 3). Part of what we measure may therefore be object-versus-background
   structure in general. On the visible frames the object direction is higher and levels off earlier, but
   $u$ is built from the input's visible frames, so part of that match holds by construction.

   ![Figure 3](figs/fig3_denoising.png)

   *Figure 3. Cosine between fixed directions and the generated contrast, averaged over blocks 10–29, at 11
   denoising steps.*

**Limits.** One remembered case and one seed; region means, not single tokens. Our only contrast case is
not a memory failure: its output drifts with the camera, so its measured regions no longer contain the
object, and its low values say nothing about memory. The measurement is correlational: it does not show
that the model needs $u$.

**Reproduce.** `python -m vmem.analysis.object_direction --clip <clip folder> --out <folder>` writes the
tables, the summary and the three figures (`index.html` in this folder explains each step).

**Next steps.** (1) Run the same measurement on a true memory-failure case from the Dev set (camera
followed, object lost). (2) Log per-token residuals of the invisible frames at a few blocks (e.g. 17) to
run the random-region control (3) and map $\pi$ over the whole frame, which shows directly whether $u$
lights up where the object should be. (3) Run the projection intervention above on the remembered case, with its two
controls, before any attempt to strengthen $u$ in failures.
