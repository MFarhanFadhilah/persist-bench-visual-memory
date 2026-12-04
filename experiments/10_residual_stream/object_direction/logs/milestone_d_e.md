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

One remembered static case (People_Blogs_4AEMa_Zt4_4_0000007_obj_0000, invisible latent frames 16–20; seed 0,
50 steps, CFG 5).

1. **The object direction builds up over the blocks and persists after the object leaves the view.** At
   step 10, $\pi$ in the invisible frames is small in the first blocks (≈0.03 at block 0) and rises gradually
   to ≈0.16 by block 7. From block 8 it stays between 0.22 and 0.48 through block 23, peaks at 0.48 at the
   output of block 17, and falls to 0.19–0.28 in blocks 24–29. The visible frames follow the same build-up
   from a higher start and carry 0.26–0.43 in blocks 10–29. A random direction of the same norm stays within
   ±0.04 at step 10 and within ±0.09 over all blocks and steps (Figure 1). (Values for blocks 0–7 are read
   off the figure.)

   ![Figure 1](figs/fig1_object_direction_by_block.png)

   *Figure 1. Strength $\pi$ of the object direction by block, step 10, remembered case. Blue: invisible
   frames 16–20; green: frames where the input still shows the object; orange: the near ring of the
   invisible frames; grey: a random direction.*

2. **The direction is concentrated.** $u$ is held by 5–140 effective channels out of 1536, depending on
   block and step, against about 512 for a random direction (Figure 2).

   ![Figure 2](figs/fig2_participation_ratio.png)

   *Figure 2. Participation ratio of $u$ by block at steps 0, 10 and 30 (log scale); dashed line: a random
   direction.*

3. **One fixed direction stays meaningful through denoising, but not all of it is object-specific.**
   Although $u^{s,b}$ is recomputed at every step and block, we ask whether one fixed direction stays
   meaningful across denoising. For each block $b \in \{10,\dots,29\}$ we freeze the object direction at
   step $s^*=10$, $u^b = u^{10,b}$, the step used in Figures 1 and 2. We chose it over $s=0$, where the
   generated tokens are still pure noise: the input tokens are clean at every step, but their residuals at
   block $b$ change with the timestep modulation and with what they attend to in the generated video. We use
   blocks 10–29 because Figure 1 shows the direction is still building up in the earlier blocks
   ($\pi \le 0.16$ in the invisible frames up to block 7). At every step we take the cosine between $u^b$ and
   the generated object-minus-background contrast, averaged over the invisible frames, and average it over
   blocks 10–29. The near-ring direction, frozen the same way, and 5,000 random directions serve as
   references.

   The frozen object direction stays aligned at every step, well above the random band (±0.035): it rises
   from 0.28 at step 0 to a peak of 0.39 at step 20 and falls to 0.23 at the last step. The object therefore
   keeps a consistent direction through denoising rather than a new one at each step. The frozen near-ring
   direction has the same shape and, from step 10 on, aligns slightly more than the object direction (0.44
   vs. 0.39 at step 20); the near ring also peaks with the object in Figure 1 (0.41 at block 17). Part of
   what we measure is therefore object-versus-background structure in general, not the object alone. On the
   visible frames the object direction is higher (≈0.54 at its plateau) and levels off earlier, but $u$ is
   built from the input's visible frames, so part of that alignment holds by construction; so does part of
   the alignment near the reference step 10 (Figure 3).

   ![Figure 3](figs/fig3_denoising.png)

   *Figure 3. Cosine between directions frozen at step 10 and the generated contrast, averaged over blocks
   10–29, at 11 denoising steps.*

**Good vs. bad case.** We do not yet report a lost-case curve. Our current lost case is not a memory
failure: its output drifts with the camera, so the reference-mask regions in its generated frames no longer
contain the object. Its $\pi$ is low even in the visible frames, which need no memory, so its low values say
nothing about memory. A fair comparison needs a lost case whose camera is followed but whose object
disappears; we will select one from the Dev set.

**Limits.** One remembered case and one seed; region means, not single tokens. The measurement is
correlational: it does not show that the model needs $u$.

**Reproduce.** `python -m vmem.analysis.object_direction --clip <clip folder> --out <folder>` writes the
tables, the summary and the three figures (`index.html` in this folder explains each step).

**Next steps.** (1) Run the same measurement on a true memory-failure case from the Dev set (camera
followed, object lost). (2) Log per-token residuals of the invisible frames at a few blocks (e.g. 17) to
run the random-region control (3) and map $\pi$ over the whole frame, which shows directly whether $u$
lights up where the object should be. (3) Run the projection intervention above on the remembered case, with its two
controls, before any attempt to strengthen $u$ in failures.
