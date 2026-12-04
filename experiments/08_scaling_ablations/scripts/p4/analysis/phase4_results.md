# Phase 4 results (registered a780aa7; judge Qwen/Qwen3.8-27B, tier B; bootstrap 2000, seed 0)

Cohort sizes: primary {'cases': 643, 'with_Y': 643, 'reliable_depth': 394}; incl_border {'cases': 928, 'with_Y': 928, 'reliable_depth': 461}; path_le_100 {'cases': 637, 'with_Y': 637, 'reliable_depth': 393}; with_pose_jump {'cases': 650, 'with_Y': 650, 'reliable_depth': 397}

## Part A (CONFIRMATORY): rule = rho(M15,Y) < 0 AND G >= 0.05 AND 2.5th pct of video bootstrap G > 0

| analysis | n | videos | rho(path,Y) | rho(M15,Y) | G | video-boot 95% | PASS | case-boot 95% | LOVO range |
|---|---|---|---|---|---|---|---|---|---|
| **primary (registered test)** | 625 | 256 | -0.506 | -0.471 | -0.034 | [-0.129, 0.063] | FAIL {'rho_M15<0': True, 'G>=0.05': False, 'G_p2.5>0': False} | [-0.107, 0.044] | [-0.056, -0.018] |
| sensitivity: with_pilot | 643 | 260 | -0.503 | -0.481 | -0.022 | [-0.114, 0.071] | FAIL {'rho_M15<0': True, 'G>=0.05': False, 'G_p2.5>0': False} | [-0.096, 0.052] | [-0.043, -0.006] |
| sensitivity: incl_border | 907 | 316 | -0.473 | -0.475 | 0.002 | [-0.091, 0.097] | FAIL {'rho_M15<0': True, 'G>=0.05': False, 'G_p2.5>0': False} | [-0.073, 0.072] | [-0.011, 0.015] |
| sensitivity: path_le_100 | 619 | 253 | -0.492 | -0.459 | -0.033 | [-0.133, 0.064] | FAIL {'rho_M15<0': True, 'G>=0.05': False, 'G_p2.5>0': False} | [-0.115, 0.051] | [-0.055, -0.016] |
| sensitivity: with_pose_jump | 632 | 258 | -0.510 | -0.474 | -0.036 | [-0.132, 0.063] | FAIL {'rho_M15<0': True, 'G>=0.05': False, 'G_p2.5>0': False} | [-0.108, 0.042] | [-0.057, -0.020] |

Registered secondary outcome, hidden motion continuity (103 cases without a track):

- no_track_0: n 625, rho(path) -0.360, rho(M15) -0.492, G 0.132 [0.034, 0.226], same rule -> PASS
- no_track_excluded: n 522, rho(path) -0.043, rho(M15) -0.328, G 0.285 [0.194, 0.383], same rule -> PASS

## Part B (secondary): logit P(lost) = b0 + b1 log max(M15, 0.1°), by direction; limit only if slope 2.5th pct > 0, M50 inside the observed range, >= 50 lost and kept, <= 10% invalid

| cohort | dir | n | lost/kept | fit | slope [95%] | M50 (deg) [95%] | inf share | invalid | status |
|---|---|---|---|---|---|---|---|---|---|
| primary | forward | 372 | 120/252 | plain | 1.303 [0.946, 1.759] | 48.11 [38.23, 63.82] | 0.000 | 0.000 | limit |
| primary | backward | 253 | 45/208 | plain | 1.198 [0.802, 1.759] | 31.40 [20.37, 63.56] | 0.001 | 0.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| incl_border | forward | 533 | 193/340 | plain | 1.161 [0.870, 1.525] | 45.78 [36.60, 58.61] | 0.000 | 0.000 | limit |
| incl_border | backward | 374 | 66/308 | plain | 0.820 [0.506, 1.223] | 65.88 [35.13, inf] | 0.046 | 0.000 | limit |
| path_le_100 | forward | 367 | 115/252 | plain | 1.286 [0.926, 1.771] | 49.72 [39.05, 66.33] | 0.000 | 0.000 | limit |
| path_le_100 | backward | 252 | 44/208 | plain | 1.179 [0.776, 1.756] | 32.05 [20.93, inf] | 0.037 | 0.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| with_pose_jump | forward | 376 | 120/256 | plain | 1.310 [0.983, 1.754] | 48.32 [37.75, 63.83] | 0.000 | 0.000 | limit |
| with_pose_jump | backward | 256 | 46/210 | plain | 1.212 [0.805, 1.752] | 31.26 [21.05, 61.18] | 0.001 | 0.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| with_pilot | forward | 382 | 126/256 | plain | 1.298 [0.954, 1.754] | 46.90 [37.05, 60.77] | 0.000 | 0.000 | limit |
| with_pilot | backward | 261 | 47/214 | plain | 1.195 [0.793, 1.716] | 31.27 [20.28, 64.06] | 0.000 | 0.000 | no limit claimed (fewer than 50 lost or 50 kept) |

## Part C (EXPLORATORY in both directions, per the step 3e gate): logit = b0 + b1 logT + b2 logZ + b3 logT logZ + b4 (logZ)^2, reliable-depth cases

| cohort | dir | n | lost/kept | fit | Z | s(Z) [95%] | T50 [95%] | support n (p10-p90) | inf share | status |
|---|---|---|---|---|---|---|---|---|---|---|
| primary | forward | 237 | 70/167 | plain | 5 | 2.261 [1.213, 4.168] | 10.16 [7.50, inf] (raw 10.16) | 55 (2.6-13.5) | 0.106 | limit |
| primary | forward | 237 | 70/167 | plain | 15 | 2.883 [2.229, 4.353] | - - (raw 21.92) | 71 (3.9-15.4) | 1.000 | extrapolation (no limit) |
| primary | forward | 237 | 70/167 | plain | 50 | 3.566 [2.662, 5.895] | 23.72 [19.43, 28.13] (raw 23.72) | 58 (7.9-49.3) | 0.000 | limit |
| primary | forward | 237 | 70/167 | plain | 200 | 4.352 [2.485, 8.151] | - - (raw 15.53) | 14 (27.9-72.5) | 1.000 | extrapolation (no limit) |
| primary | backward | 157 | 27/130 | plain | 5 | -0.311 [-4.494, 4.281] | - - (raw inf) | 28 (2.3-12.2) | 0.999 | no limit claimed (fewer than 50 lost or 50 kept) |
| primary | backward | 157 | 27/130 | plain | 15 | 3.054 [1.188, 6.993] | - - (raw 36.52) | 64 (4.8-16.1) | 1.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| primary | backward | 157 | 27/130 | plain | 50 | 6.741 [3.818, 13.226] | - - (raw 19.86) | 42 (7.1-45.8) | 0.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| primary | backward | 157 | 27/130 | plain | 200 | 10.987 [4.454, 21.683] | - - (raw 15.94) | 5 (19.8-57.3) | 1.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| incl_border | forward | 262 | 76/186 | plain | 5 | 1.807 [0.886, 3.463] | 12.74 [8.36, inf] (raw 12.74) | 59 (2.6-13.4) | 0.433 | limit |
| incl_border | forward | 262 | 76/186 | plain | 15 | 2.407 [1.795, 3.546] | - - (raw 23.21) | 80 (3.9-15.4) | 1.000 | extrapolation (no limit) |
| incl_border | forward | 262 | 76/186 | plain | 50 | 3.064 [2.184, 4.895] | 21.78 [17.87, 26.11] (raw 21.78) | 68 (8.7-47.8) | 0.000 | limit |
| incl_border | forward | 262 | 76/186 | plain | 200 | 3.822 [2.012, 6.784] | - - (raw 13.02) | 14 (27.9-72.5) | 1.000 | extrapolation (no limit) |
| incl_border | backward | 199 | 30/169 | plain | 5 | 0.050 [-3.115, 4.979] | - - (raw inf) | 43 (2.5-13.2) | 1.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| incl_border | backward | 199 | 30/169 | plain | 15 | 3.258 [1.867, 7.001] | - - (raw 31.41) | 78 (4.7-19.9) | 1.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| incl_border | backward | 199 | 30/169 | plain | 50 | 6.774 [4.556, 12.699] | - - (raw 20.53) | 48 (7.1-44.9) | 0.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| incl_border | backward | 199 | 30/169 | plain | 200 | 10.822 [5.998, 20.824] | - - (raw 19.44) | 5 (19.8-57.3) | 1.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| path_le_100 | forward | 236 | 69/167 | plain | 5 | 2.261 [1.213, 4.171] | 10.15 [7.50, inf] (raw 10.15) | 55 (2.6-13.5) | 0.106 | limit |
| path_le_100 | forward | 236 | 69/167 | plain | 15 | 2.883 [2.229, 4.353] | - - (raw 21.92) | 71 (3.9-15.4) | 1.000 | extrapolation (no limit) |
| path_le_100 | forward | 236 | 69/167 | plain | 50 | 3.565 [2.662, 5.895] | 23.72 [19.43, 28.14] (raw 23.72) | 58 (7.9-49.3) | 0.000 | limit |
| path_le_100 | forward | 236 | 69/167 | plain | 200 | 4.350 [2.474, 8.151] | - - (raw 15.53) | 14 (27.9-72.5) | 1.000 | extrapolation (no limit) |
| path_le_100 | backward | 157 | 27/130 | plain | 5 | -0.311 [-4.494, 4.281] | - - (raw inf) | 28 (2.3-12.2) | 0.999 | no limit claimed (fewer than 50 lost or 50 kept) |
| path_le_100 | backward | 157 | 27/130 | plain | 15 | 3.054 [1.188, 6.993] | - - (raw 36.52) | 64 (4.8-16.1) | 1.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| path_le_100 | backward | 157 | 27/130 | plain | 50 | 6.741 [3.818, 13.226] | - - (raw 19.86) | 42 (7.1-45.8) | 0.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| path_le_100 | backward | 157 | 27/130 | plain | 200 | 10.987 [4.454, 21.683] | - - (raw 15.94) | 5 (19.8-57.3) | 1.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| with_pose_jump | forward | 240 | 70/170 | plain | 5 | 2.320 [1.270, 4.282] | 10.16 [7.70, inf] (raw 10.16) | 57 (2.6-13.4) | 0.117 | limit |
| with_pose_jump | forward | 240 | 70/170 | plain | 15 | 2.915 [2.252, 4.310] | - - (raw 21.83) | 72 (3.8-15.3) | 1.000 | extrapolation (no limit) |
| with_pose_jump | forward | 240 | 70/170 | plain | 50 | 3.566 [2.586, 5.928] | 23.71 [19.38, 28.08] (raw 23.71) | 58 (7.9-49.3) | 0.000 | limit |
| with_pose_jump | forward | 240 | 70/170 | plain | 200 | 4.317 [2.423, 8.283] | - - (raw 15.43) | 14 (27.9-72.5) | 1.000 | extrapolation (no limit) |
| with_pose_jump | backward | 157 | 27/130 | plain | 5 | -0.311 [-4.494, 4.281] | - - (raw inf) | 28 (2.3-12.2) | 0.999 | no limit claimed (fewer than 50 lost or 50 kept) |
| with_pose_jump | backward | 157 | 27/130 | plain | 15 | 3.054 [1.188, 6.993] | - - (raw 36.52) | 64 (4.8-16.1) | 1.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| with_pose_jump | backward | 157 | 27/130 | plain | 50 | 6.741 [3.818, 13.226] | - - (raw 19.86) | 42 (7.1-45.8) | 0.000 | no limit claimed (fewer than 50 lost or 50 kept) |
| with_pose_jump | backward | 157 | 27/130 | plain | 200 | 10.987 [4.454, 21.683] | - - (raw 15.94) | 5 (19.8-57.3) | 1.000 | no limit claimed (fewer than 50 lost or 50 kept) |

Unconstrained/unreliable-depth group vs reliable subset (loss rate; shows the samples differ, does not correct the bias):
- primary forward: unconstrained n 145, loss 0.386; reliable loss 0.295; invalid 0.000, ridge share 0.000; coef {'b0': 2.680881270600755, 'b1_logT': 1.3478978238060995, 'b2_logZ': -5.86487083031578, 'b3_logTlogZ': 0.5670444014825482, 'b4_logZ2': 0.5861951849371796}
- primary backward: unconstrained n 104, loss 0.192; reliable loss 0.172; invalid 0.000, ridge share 0.054; coef {'b0': 10.437620987543324, 'b1_logT': -5.239872972305959, 'b2_logZ': -8.12076916235095, 'b3_logTlogZ': 3.062558487166658, 'b4_logZ2': 0.07727947169545578}
- incl_border forward: unconstrained n 283, loss 0.438; reliable loss 0.290; invalid 0.000, ridge share 0.000; coef {'b0': 1.9256519144314737, 'b1_logT': 0.9277531321360629, 'b2_logZ': -4.8556931585262575, 'b3_logTlogZ': 0.5461947708942929, 'b4_logZ2': 0.4984542624489388}
- incl_border backward: unconstrained n 184, loss 0.207; reliable loss 0.151; invalid 0.000, ridge share 0.009; coef {'b0': 6.574436393918669, 'b1_logT': -4.6493084690434205, 'b2_logZ': -5.816232592709521, 'b3_logTlogZ': 2.9201087677117092, 'b4_logZ2': -0.28042805261709247}
- path_le_100 forward: unconstrained n 141, loss 0.369; reliable loss 0.292; invalid 0.000, ridge share 0.000; coef {'b0': 2.6783345511428718, 'b1_logT': 1.3491468331729688, 'b2_logZ': -5.863818557958754, 'b3_logTlogZ': 0.5664591027171835, 'b4_logZ2': 0.5862793977447834}
- path_le_100 backward: unconstrained n 103, loss 0.184; reliable loss 0.172; invalid 0.000, ridge share 0.054; coef {'b0': 10.437620987543324, 'b1_logT': -5.239872972305959, 'b2_logZ': -8.12076916235095, 'b3_logTlogZ': 3.062558487166658, 'b4_logZ2': 0.07727947169545578}
- with_pose_jump forward: unconstrained n 146, loss 0.384; reliable loss 0.292; invalid 0.000, ridge share 0.000; coef {'b0': 2.4968272636796685, 'b1_logT': 1.4487337166659227, 'b2_logZ': -5.850065219587166, 'b3_logTlogZ': 0.5412698038091763, 'b4_logZ2': 0.5944836816393753}
- with_pose_jump backward: unconstrained n 107, loss 0.196; reliable loss 0.172; invalid 0.000, ridge share 0.054; coef {'b0': 10.437620987543324, 'b1_logT': -5.239872972305959, 'b2_logZ': -8.12076916235095, 'b3_logTlogZ': 3.062558487166658, 'b4_logZ2': 0.07727947169545578}

Geometric first-crossing check (not an estimate; threshold = part B M50 per direction, an interpretation: the registration does not name the threshold):
- forward: threshold_deg (part B M50): 48.11, 5: no solution, 15: no solution, 50: no solution, 200: 20.65
- backward: threshold_deg (part B M50): 31.40, 5: no solution, 15: no solution, 50: 20.19, 200: 10.25

## Part D (EXPLORATORY): (log Z)^2 term
- primary forward: b4 0.586 [-0.239, 1.267]; loss minimal at Z = 46.2 (median path 11.2), interior minimum: True
- primary backward: b4 0.077 [-2.690, 1.776]; loss minimal at Z = 221.9 (median path 10.8), interior minimum: True
- incl_border forward: b4 0.498 [-0.106, 1.159]; loss minimal at Z = 34.6 (median path 11.2), interior minimum: True
- incl_border backward: b4 -0.280 [-2.063, 1.077]; loss minimal at Z = 300.0 (median path 11.0), interior minimum: False
- path_le_100 forward: b4 0.586 [-0.239, 1.267]; loss minimal at Z = 46.2 (median path 11.2), interior minimum: True
- path_le_100 backward: b4 0.077 [-2.690, 1.776]; loss minimal at Z = 221.9 (median path 10.8), interior minimum: True
- with_pose_jump forward: b4 0.594 [-0.228, 1.248]; loss minimal at Z = 45.6 (median path 11.1), interior minimum: True
- with_pose_jump backward: b4 0.077 [-2.690, 1.776]; loss minimal at Z = 221.9 (median path 10.8), interior minimum: True

## Part E (registered secondary, negative control): paired G_RCM - G_GEN3C on common cases

n 625: G_RCM -0.034, G_GEN3C 0.089 [-0.004, 0.188], difference -0.123 [-0.244, -0.010]; GEN3C rho(path) -0.019, rho(M15) -0.107

## Part F (EXPLORATORY)

rho(M(D), Y): 5 -0.260, 10 -0.437, 15 -0.471, 20 -0.447, 30 -0.409, 50 -0.322, 100 -0.212, P (D = inf) -0.266, path -0.506
dir_dominant: backward n 143 loss 0.175 rho(path) -0.470; forward n 220 loss 0.350 rho(path) -0.647; sideways n 260 loss 0.242 rho(path) -0.403; vertical n 2 loss 0.000 rho(path) -
visible permanence: rho(path) -0.296, rho(M15) -0.269
off-centre multivariable (n 625, plain): log_path 2.694 [2.126, 3.495], forward 1.076 [0.661, 1.574], start_turn_deg -0.007 [-0.048, 0.029], offcentre0_deg 0.085 [0.021, 0.166]
