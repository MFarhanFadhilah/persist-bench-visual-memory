# E2-R results (judge Qwen/Qwen3.8-27B, tier B; video bootstrap 2000, seed 0)

Cohort: Phase 4 A/B 625 -> 44 without the measure -> 581 cases (244 videos); median path 11.15; rotation unit 10°.

## Primary (registered): logit P(lost) on c(log path), forward, rot10, offcentre0, c(log path) x rot10

- ReCamMaster: n 581 (155 lost, 244 videos), fit plain; rotation (per 10°, at the median path) -0.396 [-1.238, +0.270]; path x rotation -0.108 [-1.340, +1.499]; log path +2.925 [+1.923, +4.185]; status ok: rotation not established, interaction not established; invalid 0.000, ridge 0.000; AIC 388.4
- GEN3C (negative control): n 581 (66 lost, 244 videos), fit plain; rotation (per 10°, at the median path) +0.486 [-0.184, +1.109]; path x rotation -0.168 [-0.931, +0.746]; log path +0.315 [-0.584, +0.957]; status ok: rotation not established, interaction not established; invalid 0.000, ridge 0.000; AIC 387.4
- ReCamMaster - GEN3C, rotation term: -0.881 [-1.901, +0.030]

## Secondary (registered): hidden motion continuity, OLS on the same terms

- no_track_0: n 581; rotation -0.012 [-0.069, +0.040] -> not established; path x rotation +0.041 [-0.011, +0.103] -> not established; log path -0.183 [-0.230, -0.142]
- no_track_excluded: n 481; rotation -0.008 [-0.070, +0.047] -> not established; path x rotation +0.035 [-0.053, +0.128] -> not established; log path -0.062 [-0.140, +0.017]
- cases without a hidden track: 100

## Depth, H1 two-sided (registered; reliable depth only)

n reliable 360
- + log depth0 (one-sided): n 360 (90 lost, 166 videos), fit plain; rotation (per 10°, at the median path) -0.374 [-1.557, +0.565]; path x rotation +0.224 [-2.018, +3.005]; log path +3.174 [+1.585, +5.388]; log_depth0 -0.572 [-1.201, -0.007] -> lowers loss; status ok: rotation not established, interaction not established; invalid 0.000, ridge 0.000; AIC 247.8
- + |log depth0 - log 15| (two-sided): n 360 (90 lost, 166 videos), fit plain; rotation (per 10°, at the median path) -0.488 [-1.700, +0.296]; path x rotation -0.472 [-2.195, +2.363]; log path +2.687 [+1.286, +4.444]; abs_log_depth_minus_log15 +1.140 [+0.120, +2.084] -> raises loss; status ok: rotation not established, interaction not established; invalid 0.000, ridge 0.000; AIC 241.6

## Three-way (registered, 11/22): median splits of path, input-rotation motion and depth

- ReCamMaster, depth0: n 360 (90 lost); cells (path, rotation, depth term) HHH 0.44 (n 73), HHL 0.13 (n 23), HLH 0.56 (n 55), HLL 0.38 (n 29), LHH 0.00 (n 31), LHL 0.08 (n 53), LLH 0.10 (n 21), LLL 0.09 (n 75); highest HLH; HHH - rest +0.236 [+0.095, +0.376]; cells with n < 10: none -> not established
- ReCamMaster, abs_log_depth_minus_log15: n 360 (90 lost); cells (path, rotation, depth term) HHH 0.47 (n 57), HHL 0.21 (n 39), HLH 0.62 (n 50), HLL 0.32 (n 34), LHH 0.13 (n 31), LHL 0.00 (n 53), LLH 0.14 (n 42), LLL 0.06 (n 54); highest HLH; HHH - rest +0.266 [+0.093, +0.415]; cells with n < 10: none -> not established
- GEN3C, depth0: n 360 (28 lost); cells (path, rotation, depth term) HHH 0.08 (n 73), HHL 0.13 (n 23), HLH 0.04 (n 55), HLL 0.10 (n 29), LHH 0.03 (n 31), LHL 0.08 (n 53), LLH 0.10 (n 21), LLL 0.09 (n 75); highest HHL; HHH - rest +0.006 [-0.060, +0.083]; cells with n < 10: none -> not established

## Sensitivity and by direction (registered, descriptive)

- rot_max: n 581 (155 lost, 244 videos), fit plain; rotation (per 10°, at the median path) -0.233 [-0.574, +0.051]; path x rotation +0.082 [-0.498, +0.819]; log path +2.673 [+1.542, +4.125]; status ok: rotation not established, interaction not established; invalid 0.000, ridge 0.000; AIC 387.2
- input_turn_max: n 581 (155 lost, 244 videos), fit plain; rotation (per 10°, at the median path) -0.241 [-0.465, -0.086]; path x rotation +0.143 [-0.116, +0.515]; log path +2.033 [+0.295, +3.820]; status ok: rotation lowers loss, interaction not established; invalid 0.000, ridge 0.000; AIC 372.9
- with_residual: n 581 (155 lost, 244 videos), fit plain; rotation (per 10°, at the median path) -0.376 [-1.231, +0.312]; path x rotation -0.156 [-1.348, +1.481]; log path +2.959 [+1.908, +4.234]; resid10 +0.217 [-0.366, +0.745] -> not established; status ok: rotation not established, interaction not established; invalid 0.000, ridge 0.000; AIC 389.6
- forward only: n 358 (117 lost, 193 videos), fit ridge; rotation (per 10°, at the median path) -0.462 [-1.133, +0.176]; path x rotation +0.559 [-0.481, +1.593]; log path +1.833 [+1.235, +2.836]; status ok: rotation not established, interaction not established; invalid 0.000, ridge 0.798
- backward only: n 223 (38 lost, 125 videos), fit ridge; rotation (per 10°, at the median path) -0.780 [-2.591, +0.597]; path x rotation +0.349 [-1.330, +2.741]; log path +3.276 [+2.412, +4.097]; status no claim (fewer than 50 lost or 50 kept); invalid 0.000, ridge 1.000
