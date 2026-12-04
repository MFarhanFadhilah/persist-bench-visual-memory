"""Export the weights-analysis numbers for the demo page (kept case): work/wts_data.json"""
import sys; sys.path.insert(0, '.'); sys.argv = ['x', 'kept']
import numpy as np, json, io, contextlib, wts
with contextlib.redirect_stdout(io.StringIO()):
    import qk_test2 as Q, ov_test as O
T = Q.T; c = T.c
hw = np.load(f'{wts.S}/work/headwrite_kept.npz')
STEPS = [0, 10, 30]
out = {'steps': STEPS, 'meas': [], 'pred': [], 'C': [], 'copy': [], 'blockSum': [], 'blockMeas': [], 'valid': []}
sizes = c.sizes; hid = c.hidden
qo = [c.gid(0, t, 0) for t in hid if sizes[c.gid(0, t, 0)] > 0]; qb = [c.gid(0, t, 2) for t in hid if sizes[c.gid(0, t, 2)] > 0]
def cosv(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
for i, st in enumerate(STEPS):
    si, sm = T.steps_s.index(st), T.steps_m.index(st); t = wts.timestep(st)
    meas = np.array([T.enrich_measured(np.asarray(Q.M[sm, b], np.float64)) for b in range(30)])
    pr = np.full((30, 12), np.nan)
    for b in range(1, 30): pr[b] = Q.pred(b, si, t, True)
    rnd = lambda a, d: [[None if not np.isfinite(v) else round(float(v), d) for v in row] for row in a]
    out['meas'].append(rnd(meas, 1)); out['pred'].append(rnd(pr, 1))
    out['C'].append(rnd(hw['C_out'][i], 4)); out['copy'].append(rnd(hw['copy_in'][i], 2))
    out['blockSum'].append([None if not np.isfinite(v) else round(float(v), 4) for v in np.nansum(hw['C_out'][i], 1) * np.where(np.isnan(hw['C_out'][i]).all(1), np.nan, 1)])
    out['blockMeas'].append([None if not np.isfinite(v) else round(float(v), 4) for v in hw['meas'][i]])
    cs = [None]
    for b in range(1, 30):
        ro = np.mean([O.rebuild(b, si, sm, t, g) for g in qo], 0) - np.mean([O.rebuild(b, si, sm, t, g) for g in qb], 0)
        mo = np.mean([np.asarray(O.A[si, b, g], np.float64) for g in qo], 0) - np.mean([np.asarray(O.A[si, b, g], np.float64) for g in qb], 0)
        cs.append(round(cosv(ro, mo), 3))
    out['valid'].append(cs)
    from scipy.stats import spearmanr
    out.setdefault('rho', []).append(round(float(spearmanr(np.log(np.maximum(meas[1:], 1e-3)).ravel(), np.log(np.maximum(pr[1:], 1e-3)).ravel())[0]), 3))
json.dump(out, open(f'{wts.S}/work/wts_data.json', 'w'), separators=(',', ':'))
print(len(json.dumps(out, separators=(',', ':'))), out['rho'], out['valid'][1][18])
