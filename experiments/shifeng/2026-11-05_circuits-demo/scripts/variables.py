"""The object as a variable in the residual stream (group means, E3M states)."""
import sys, json; sys.path.insert(0, '.')
import numpy as np
from clip import Clip, OBJ, NEAR, BG, F, S

def unit(v): return v / (np.linalg.norm(v) + 1e-12)

def analyse(case):
    c = Clip(case)
    R = c.arr('residual'); A = c.arr('attention_write')
    steps = c.steps['states']; blocks = c.blocks['states']
    vis_in = c.input_visible; hid = c.hidden
    nS, nB = len(steps), len(blocks)
    out = {'steps': steps, 'blocks': blocks, 'hidden': hid, 'inputVisible': vis_in,
           'genVisible': c.generated_visible}
    proj = np.full((nS, nB, F), np.nan); cosv = np.full((nS, nB, F), np.nan)
    projN = np.full((nS, nB, F), np.nan)
    aw = np.full((nS, nB, F), np.nan); other = np.full((nS, nB, F), np.nan)
    unorm = np.zeros((nS, nB)); pr = np.zeros((nS, nB)); top10 = np.zeros((nS, nB))
    ucos_next = np.zeros((nS, nB)); rand_proj = np.zeros((nS, nB))
    rng = np.random.default_rng(0)
    topch = {}
    for si in range(nS):
        Rs = np.asarray(R[si], np.float64); As = np.asarray(A[si], np.float64)
        prev_u = None
        for bi in range(nB):
            x = Rs[bi]; a = As[bi]
            u = c.wmean(x, c.groups(1, vis_in, OBJ)) - c.wmean(x, c.groups(1, vis_in, BG))
            un = np.linalg.norm(u); uh = u / un
            unorm[si, bi] = un
            pr[si, bi] = (u**2).sum()**2 / (u**4).sum()
            top10[si, bi] = np.sort(u**2)[::-1][:10].sum() / (u**2).sum()
            topch[(si, bi)] = np.argsort(-np.abs(u))[:20]
            r = unit(rng.standard_normal(u.shape))
            for t in range(F):
                go, gb = c.gid(0, t, OBJ), c.gid(0, t, BG)
                if c.sizes[go] == 0 or c.sizes[gb] == 0: continue
                ct = x[go] - x[gb]
                proj[si, bi, t] = ct @ uh
                projN[si, bi, t] = ct @ uh / un
                cosv[si, bi, t] = ct @ uh / np.linalg.norm(ct)
                at = a[go] - a[gb]
                aw[si, bi, t] = at @ uh / un
                if bi > 0:
                    cprev = Rs[bi-1][go] - Rs[bi-1][gb]
                    other[si, bi, t] = ((ct - cprev) - at) @ uh / un
            rand_proj[si, bi] = np.nanmean([(x[c.gid(0,t,OBJ)] - x[c.gid(0,t,BG)]) @ r / un for t in hid])
            if prev_u is not None: ucos_next[si, bi] = uh @ prev_u
            prev_u = uh
    out.update(proj=proj, projN=projN, cos=cosv, attnWrite=aw, other=other, unorm=unorm, pr=pr, top10=top10,
               ucosPrev=ucos_next, randProj=rand_proj)
    # channel overlap of the object direction across blocks (step 10)
    si = steps.index(10)
    jac = np.zeros((nB, nB))
    for i in range(nB):
        for j in range(nB):
            a_, b_ = set(topch[(si, i)]), set(topch[(si, j)])
            jac[i, j] = len(a_ & b_) / len(a_ | b_)
    out['topJaccard'] = jac
    # massive channels: largest |mean residual| over all groups
    x = np.asarray(R[si], np.float64)
    meanabs = np.abs(x[:, c.sizes > 0].mean(1))      # (blocks, 1536)
    out['massive'] = [list(map(int, np.argsort(-meanabs[b])[:5])) for b in range(nB)]
    out['topch10'] = [list(map(int, topch[(si, b)][:8])) for b in range(nB)]
    return c, out

if __name__ == '__main__':
    case = sys.argv[1]
    c, o = analyse(case)
    np.savez_compressed(S / 'work' / f'vars_{case}.npz', **{k: np.asarray(v) for k, v in o.items()})
    steps, hid = o['steps'], o['hidden']; gv = o['genVisible']
    print(case, 'steps', steps, 'hidden', hid, 'genVisible', gv)
    for st in [0, 10, 30]:
        si = steps.index(st)
        print(f'step {st}: projN hidden (mean)  by block:', np.round(np.nanmean(o['projN'][si][:, hid], 1), 2))
        print(f'         projN visible (mean) by block:', np.round(np.nanmean(o['projN'][si][:, gv], 1), 2))
        print(f'         cos hidden by block:          ', np.round(np.nanmean(o['cos'][si][:, hid], 1), 2))
        print(f'         attn write hidden by block:   ', np.round(np.nanmean(o['attnWrite'][si][:, hid], 1), 2))
        print(f'         other (xattn+mlp) hidden:     ', np.round(np.nanmean(o['other'][si][:, hid], 1), 2))
        print(f'         random-direction control:     ', np.round(o['randProj'][si], 2))
        print(f'         PR of object dir (of 1536):   ', np.round(o['pr'][si]).astype(int))
        print(f'         top10 channel share:          ', np.round(o['top10'][si], 2))
        print(f'         cos(u_b, u_b-1):              ', np.round(o['ucosPrev'][si], 2))
    print('top channels per block (step 10):', o['topch10'][::3])
    print('massive channels per block:', o['massive'][::3])
