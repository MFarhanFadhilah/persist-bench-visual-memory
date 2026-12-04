"""Rebuild block b's attention write for the hidden frames from weights + measured attention (group means), compare with E3M's measured write."""
import sys; sys.path.insert(0, '.')
import numpy as np, wts
from clip import Clip, OBJ, NEAR, BG, F
case = sys.argv[1] if len(sys.argv) > 1 else 'kept'
c = Clip(case); R = c.arr('residual'); A = c.arr('attention_write'); M = c.arr('mass')
steps_s, steps_m = c.steps['states'], c.steps['masses']
sizes = c.sizes; hid = c.hidden
def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def rebuild(b, si, sm, t, qg, per_head=False):
    x = np.asarray(R[si, b - 1], np.float64); x[sizes == 0] = 0
    ix, gt = wts.attn_input(b, x, t); q, k, v = wts.qkv(b, ix)
    a = np.asarray(M[sm, b][:, qg, :], np.float64)             # (12, 126) attention of query group qg
    z = np.concatenate([a[h] @ v[:, h*128:(h+1)*128] for h in range(12)])     # (1536)
    p = f'blocks.{b}.'
    o = z @ wts.W(p + 'self_attn.o.weight').T + wts.W(p + 'self_attn.o.bias')
    w = gt * (o @ wts.W(p + 'projector.weight').T + wts.W(p + 'projector.bias'))
    if not per_head: return w
    ph = []
    for h in range(12):
        zh = np.zeros(1536); zh[h*128:(h+1)*128] = a[h] @ v[:, h*128:(h+1)*128]
        ph.append(gt * ((zh @ wts.W(p + 'self_attn.o.weight').T) @ wts.W(p + 'projector.weight').T))   # no biases: they are not per head
    return w, np.array(ph)

if __name__ == '__main__':
    qo = [c.gid(0, t, OBJ) for t in hid if sizes[c.gid(0, t, OBJ)] > 0]; qb = [c.gid(0, t, BG) for t in hid if sizes[c.gid(0, t, BG)] > 0]
    for st in [0, 10, 30]:
        si, sm = steps_s.index(st), steps_m.index(st); t = wts.timestep(st)
        print(f'--- {case} step {st} (t={t:.0f}): hidden frames, object-minus-background write; cosine of rebuilt vs measured, and norm ratio')
        for b in [5, 10, 15, 18, 22, 26, 29]:
            ro = np.mean([rebuild(b, si, sm, t, g) for g in qo], 0); rb = np.mean([rebuild(b, si, sm, t, g) for g in qb], 0)
            mo = np.mean([np.asarray(A[si, b, g], np.float64) for g in qo], 0); mb = np.mean([np.asarray(A[si, b, g], np.float64) for g in qb], 0)
            print(f'  block {b:2d}: object write cos {cos(ro, mo):.2f}  background write cos {cos(rb, mb):.2f}  difference cos {cos(ro - rb, mo - mb):.2f}  |diff| rebuilt/measured {np.linalg.norm(ro - rb) / np.linalg.norm(mo - mb):.2f}')
