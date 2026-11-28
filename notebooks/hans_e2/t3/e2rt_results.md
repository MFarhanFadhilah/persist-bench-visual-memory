# E2-RT results (judge Qwen/Qwen3.8-27B, tier B; video bootstrap 2000, seed 0)

Cohort: Phase 4 primary A/B, 625 cases, 256 videos; median path 11.01; share with max_target_turn_deg > 30: 0.269. Turn per 10 degrees.

## Primary (registered): logit P(lost) on c(log path), forward, turn10

- ReCamMaster: n 625 (165 lost), 256 videos; c_log_path +2.780 [+2.172, +3.593] -> raises loss; forward +0.674 [+0.180, +1.229] -> raises loss; turn10 +0.192 [+0.102, +0.282] -> raises loss; fit plain, status ok

## Registered secondary

- (a) has_drastic_rotation instead of turn10: n 625 (165 lost), 256 videos; c_log_path +2.707 [+2.107, +3.529] -> raises loss; forward +0.895 [+0.442, +1.387] -> raises loss; drastic +0.920 [+0.334, +1.511] -> raises loss; fit plain, status ok
- (b) hidden motion continuity, no track = 0 (OLS): n 625, 256 videos; c_log_path -0.140 [-0.171, -0.104] -> lowers the score; forward -0.115 [-0.153, -0.079] -> lowers the score; turn10 -0.013 [-0.019, -0.007] -> lowers the score
- (b) hidden motion continuity, no track excluded (OLS): n 522, 221 videos; c_log_path -0.016 [-0.051, +0.018] -> not established; forward -0.082 [-0.121, -0.046] -> lowers the score; turn10 -0.017 [-0.024, -0.011] -> lowers the score
  cases without a hidden track: 103
- (c) GEN3C (negative control): n 625 (77 lost), 256 videos; c_log_path -0.015 [-0.310, +0.288] -> not established; forward +0.711 [+0.187, +1.336] -> raises loss; turn10 +0.144 [+0.074, +0.209] -> raises loss; fit plain, status ok

## Sensitivity (registered, descriptive)

- (d) + offcentre0_deg: n 625 (165 lost), 256 videos; c_log_path +2.787 [+2.191, +3.604] -> raises loss; forward +0.668 [+0.172, +1.226] -> raises loss; turn10 +0.181 [+0.085, +0.277] -> raises loss; offcentre0_deg +0.042 [-0.035, +0.120] -> not established; fit plain, status ok
- (e) + c(log path) x turn10: n 625 (165 lost), 256 videos; c_log_path +3.369 [+2.432, +4.425] -> raises loss; forward +0.725 [+0.207, +1.308] -> raises loss; turn10 +0.206 [+0.114, +0.289] -> raises loss; c_log_path_x_turn10 -0.175 [-0.278, -0.004] -> lowers loss; fit plain, status ok
