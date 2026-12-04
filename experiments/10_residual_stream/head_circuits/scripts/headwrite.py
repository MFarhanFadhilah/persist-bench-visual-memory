"""Per-head write of the building direction into the hidden frames, from weights + measured attention (kept case).
C[s,b,h] = (write_h(hidden object) - write_h(hidden background)) . u / |u|, u = input building minus input background at that block's output (u_out)
and entering it (u_in). Biases are not per head, so sum_h C + bias term ~ measured."""
import sys; sys.path.insert(0, '.')
import numpy as np, wts, os
from clip import Clip, OBJ, NEAR, BG, F
case = sys.argv[1] if len(sys.argv) > 1 else 'kept'
c = Clip(case); R = c.arr('residual'); A = c.arr('attention_write'); M = c.arr('mass')
steps_s, steps_m = c.steps['states'], c.steps['masses']
sizes = c.sizes; hid = c.hidden; vis_in = c.input_visible
qo = [c.gid(0, t, OBJ) for t in hid if sizes[c.gid(0, t, OBJ)] > 0]; qb = [c.gid(0, t, BG) for t in hid if sizes[c.gid(0, t, BG)] > 0]
def udir(x):
    return c.wmean(x, c.groups(1, vis_in, OBJ)) - c.wmean(x, c.groups(1, vis_in, BG))
out = {}
STEPS = [0, 10, 30]
C_out = np.full((len(STEPS), 30, 12), np.nan); C_in = np.full_like(C_out, np.nan)
meas = np.full((len(STEPS), 30), np.nan); bias_term = np.full((len(STEPS), 30), np.nan); cp_in = np.full_like(C_out, np.nan)
for i, st in enumerate(STEPS):
    si, sm = steps_s.index(st), steps_m.index(st); t = wts.timestep(st)
    for b in range(1, 30):
        x = np.asarray(R[si, b - 1], np.float64); x[sizes == 0] = 0
        ix, gt = wts.attn_input(b, x, t); q, k, v = wts.qkv(b, ix)
        vh = v.reshape(126, 12, 128)
        P = wts.W(f'blocks.{b}.projector.weight'); Wo = wts.W(f'blocks.{b}.self_attn.o.weight')
        OV = [gt[:, None] * (P @ Wo[:, h*128:(h+1)*128]) for h in range(12)]      # (1536, 128) each, gate applied
        a = np.asarray(M[sm, b], np.float64)                                      # (12, 126, 126)
        def head_writes(groups):
            z = np.einsum('hqk,khd->hqd', a[:, groups], vh).mean(1)               # (12, 128): mean over the query groups
            return np.stack([OV[h] @ z[h] for h in range(12)])                    # (12, 1536)
        w = head_writes(qo) - head_writes(qb)                                     # (12, 1536)
        uo = udir(np.asarray(R[si, b], np.float64)); ui = udir(np.asarray(R[si, b - 1], np.float64))
        C_out[i, b] = w @ uo / np.linalg.norm(uo) / np.linalg.norm(uo)
        C_in[i, b] = w @ ui / np.linalg.norm(ui) / np.linalg.norm(ui)
        # copy score: what the head writes when it reads the building instead of the background (value difference of the two input groups)
        dB = (vh[c.groups(1, vis_in, OBJ)] * sizes[c.groups(1, vis_in, OBJ)][:, None, None]).sum(0) / sizes[c.groups(1, vis_in, OBJ)].sum() \
           - (vh[c.groups(1, vis_in, BG)] * sizes[c.groups(1, vis_in, BG)][:, None, None]).sum(0) / sizes[c.groups(1, vis_in, BG)].sum()
        for h in range(12):
            wh = OV[h] @ dB[h]; cp_in[i, b, h] = float(wh @ ui / (np.linalg.norm(wh) * np.linalg.norm(ui) + 1e-12))
        mo = np.mean([np.asarray(A[si, b, g], np.float64) for g in qo], 0) - np.mean([np.asarray(A[si, b, g], np.float64) for g in qb], 0)
        meas[i, b] = mo @ uo / np.linalg.norm(uo) ** 2
        bias_term[i, b] = meas[i, b] - C_out[i, b].sum()
    print('step', st, 'done', flush=True)
np.savez(f'{os.environ["CIRCUITS_WORK"]}/work/headwrite_{case}.npz', steps=STEPS, C_out=C_out, C_in=C_in, meas=meas, bias_term=bias_term, copy_in=cp_in)
for i, st in enumerate(STEPS):
    print(f'--- step {st}: block 18, contribution of each head to the building direction in the hidden frames (fraction of the input\'s own contrast, u at block output)')
    print('   heads 0..11:', np.round(C_out[i, 18], 3), ' sum', round(float(C_out[i, 18].sum()), 3), ' measured block write', round(float(meas[i, 18]), 3))
    print('   copy score cos(write when reading the building, u_in):', np.round(cp_in[i, 18], 2))
    flat = [(abs(C_out[i, b, h]), b, h) for b in range(1, 30) for h in range(12)]
    flat.sort(reverse=True)
    print('   top-12 heads by |C|:', [(f'{b}.{h}', round(float(C_out[i, b, h]), 3)) for _, b, h in flat[:12]])
    print('   per-block: sum of heads vs measured:', [(b, round(float(C_out[i, b].sum()), 2), round(float(meas[i, b]), 2)) for b in (10, 15, 17, 18, 19, 22, 26)])
