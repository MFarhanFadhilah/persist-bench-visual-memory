"""Does the QK weight predict which heads read the input's building? predicted (from group means, no RoPE, no camera term)
vs measured (E3M attention mass), direct route, kept case."""
import sys; sys.path.insert(0, '.')
import numpy as np, wts
from scipy.stats import spearmanr
from clip import Clip, OBJ, NEAR, BG, F
case = sys.argv[1] if len(sys.argv) > 1 else 'kept'
c = Clip(case)
R = c.arr('residual'); M = c.arr('mass')
steps_s, steps_m = c.steps['states'], c.steps['masses']
G = 126
sizes = c.sizes.astype(np.float64)
hid = c.hidden
q_groups = [c.gid(0, t, OBJ) for t in hid if sizes[c.gid(0, t, OBJ)] > 0]
key_set = [g for g in c.groups(1, c.input_visible, OBJ)]       # input building groups
tok_share = sizes[key_set].sum() / sizes.sum()
valid = sizes > 0

def enrich_measured(mass_b):             # (12, 126, 126) -> (12,)
    sh = mass_b[:, q_groups][:, :, key_set].sum(-1).mean(-1)
    return sh / tok_share

def enrich_pred(b, si, t, use_rope=False):
    x = np.asarray(R[si, b - 1], np.float64)          # residual entering block b
    ix, gt = wts.attn_input(b, x, t)
    q, k, v = wts.qkv(b, ix)
    out = np.zeros(12)
    for h in range(12):
        qh = q[:, h * 128:(h + 1) * 128]; kh = k[:, h * 128:(h + 1) * 128]
        s = qh[q_groups] @ kh.T / np.sqrt(128)         # (nq, 126)
        lw = np.log(np.maximum(sizes, 1e-9))[None] + s
        lw[:, ~valid] = -np.inf
        lw -= lw.max(1, keepdims=True)
        a = np.exp(lw); a /= a.sum(1, keepdims=True)
        out[h] = a[:, key_set].sum(1).mean() / tok_share
    return out

if __name__ == '__main__':
    for st in [0, 10, 30]:
        si, sm = steps_s.index(st), steps_m.index(st)
        t = wts.timestep(st)
        meas = np.array([enrich_measured(np.asarray(M[sm, b], np.float64)) for b in range(30)])    # (30, 12)
        pred = np.full((30, 12), np.nan)
        for b in range(1, 30): pred[b] = enrich_pred(b, si, t)
        m, p = np.log(np.maximum(meas[1:], 1e-3)).ravel(), np.log(np.maximum(pred[1:], 1e-3)).ravel()
        print(f'{case} step {st} t={t:.0f}: Spearman over 348 heads = {spearmanr(m, p)[0]:.3f}; Pearson(log) = {np.corrcoef(m, p)[0,1]:.3f}')
        print('   block 18 measured', np.round(meas[18], 1)); print('   block 18 predicted', np.round(pred[18], 1))
        top = np.argsort(-meas[1:].ravel())[:15] + 12
        print('   top-15 measured heads (b.h):', [f'{i//12}.{i%12}' for i in top], ' predicted rank of them:',
              [int((pred[1:].ravel() > pred.ravel()[i]).sum()) + 1 for i in top])
