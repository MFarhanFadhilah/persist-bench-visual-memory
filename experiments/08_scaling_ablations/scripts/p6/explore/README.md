# Phase 6, exploratory: tower proxy and power (27 Nov 2026) (Hans)

Decided after the result; not part of the registered verdict. Script `explore_p6.py` (p6_read.py's loading and
pairing; no GPU), run on the results tar's `metrics/` and `checks/`. Tier A: compare only the two Phase 6 arms.

- **Proxy, per clip (40):** Spearman(tower iou_hidden, MC_inv) = **+0.889** (p = 2e-14). Clips in place by tower's
  rule (present_hidden >= 0.5, iou_hidden >= 0.15): 18, mean MC_inv 0.765; not in place: 22, mean 0.238.
- **Proxy, paired (20, `ttm_masked_scale` - `x1.0`):** Spearman(d iou_hidden, d MC_inv) = **+0.848** (p = 2.4e-06);
  same sign in **14/16 = 88%** (4 cases with a zero difference in either measure left out). So tower.py's placement
  tracks PersistBench's primary well here, both per clip and per case change.
- **Power** (resample the observed differences with replacement, registered rule: one-sided Wilcoxon p < 0.05 and
  mean > 0; 2,000 draws, seed 0):

  | population assumed | n = 20 | n = 30 | n = 40 | n = 60 |
  |---|---|---|---|---|
  | all 20 cases (mean +0.074) | 0.26 | 0.32 | 0.38 | 0.48 |
  | factor < 1 only, 11 cases (mean +0.185) | 0.69 | 0.84 | 0.92 | 0.99 |

- **Reading:** at the observed effect, Phase 6 had ~1-in-4 power and even 60 cases would not reach 50%. If the
  shrunk-factor cases were the population, ~30 cases would give ~0.8. Both rest on 20 (or 11) observed differences
  from one seed, and the factor split was chosen after seeing the result, so the second row is optimistic.

`python notebooks/hans_e1/p6/explore/explore_p6.py --metrics ~/e3m_results/p6/pod/p6/metrics --checks ~/e3m_results/p6/pod/p6/checks`
