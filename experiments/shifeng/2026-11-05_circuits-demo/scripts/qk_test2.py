import sys; sys.path.insert(0, '.')
import numpy as np, wts
from scipy.stats import spearmanr
from clip import Clip, OBJ, F
import qk_test as T
c = T.c; sizes = T.sizes; R = T.R; M = T.M
tg = c.token_group; idx = np.arange(tg.size)
fr = (idx // (30 * 52)) % 21 + 21 * ((idx // (21 * 30 * 52)) == 1)
hh = (idx // 52) % 30; ww = idx % 52
cen = np.zeros((126, 3))
for g in range(126):
    m = tg == g
    if m.any(): cen[g] = [fr[m].mean(), hh[m].mean(), ww[m].mean()]
cosr, sinr = wts.rope_pairs(cen[:, 0], cen[:, 1], cen[:, 2])
def pred(b, si, t, rope_on=True):
    x = np.asarray(R[si, b - 1], np.float64)
    ix, gt = wts.attn_input(b, x, t); q, k, v = wts.qkv(b, ix)
    if rope_on: q = wts.rope(q, cosr, sinr); k = wts.rope(k, cosr, sinr)
    out = np.zeros(12)
    for h in range(12):
        qh = q[:, h*128:(h+1)*128]; kh = k[:, h*128:(h+1)*128]
        s = qh[T.q_groups] @ kh.T / np.sqrt(128)
        lw = np.log(np.maximum(sizes, 1e-9))[None] + s; lw[:, ~T.valid] = -np.inf; lw -= lw.max(1, keepdims=True)
        a = np.exp(lw); a /= a.sum(1, keepdims=True); out[h] = a[:, T.key_set].sum(1).mean() / T.tok_share
    return out
for st in [0, 10, 30]:
    si, sm = T.steps_s.index(st), T.steps_m.index(st); t = wts.timestep(st)
    meas = np.array([T.enrich_measured(np.asarray(M[sm, b], np.float64)) for b in range(30)])
    for rp in (False, True):
        pr = np.full((30, 12), np.nan)
        for b in range(1, 30): pr[b] = pred(b, si, t, rp)
        a, bb = np.log(np.maximum(meas[1:], 1e-3)).ravel(), np.log(np.maximum(pr[1:], 1e-3)).ravel()
        print(f'step {st} rope={rp}: Spearman {spearmanr(a, bb)[0]:.3f}; block 18 pred', np.round(pr[18], 1))
