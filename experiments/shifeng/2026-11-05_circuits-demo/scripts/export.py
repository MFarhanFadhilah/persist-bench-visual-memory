"""Everything the circuits page shows, from the E3M arrays (gs://persistbench-e3m-outputs/vmem-e3m/outputs/E3M/baseline)."""
import sys, json, base64; sys.path.insert(0, '.')
import numpy as np
from clip import Clip, OBJ, NEAR, BG, F, S
from circuits import head_routes, two_hop
import common as cm
from geom import centroid, shift

def r(x, d=2):
    a = np.asarray(x, np.float64)
    return np.where(np.isfinite(a), np.round(a, d), None).tolist()

def b64i8(a, scale):
    q = np.clip(np.round(np.nan_to_num(np.asarray(a, np.float64)) * scale), -127, 127).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode()

site = json.load(open(S / 'ref' / 'site.json'))
OUT = {'cases': {}}
for case in ['kept', 'lost']:
    c = Clip(case); meta = json.load(open(c.path / 'meta.json'))
    D = {'uid': site['explorer']['cases'][case]['uid'], 'hidden': c.hidden, 'inputVisible': c.input_visible,
         'genVisible': c.generated_visible}
    D['meta'] = {k: meta.get(k) for k in ('seed', 'config_hash', 'repo_commit', 'recammaster_commit', 'case', 'condition') if k in meta}
    # ---------- per-head routes, all 27 mass steps
    mass = c.arr('mass'); msteps = c.steps['masses']
    routes = {'steps': msteps, 'direct': [], 'hop1': [], 'hop2': []}
    pairs = {}
    gate_h = []; gate_reg = []; addr_obj = []; addr_bg = []; vdec = []
    inp_all = [c.gid(1, t, k) for t in range(F) for k in range(3) if c.sizes[c.gid(1, t, k)] > 0]
    inobj = c.groups(1, c.input_visible, OBJ)
    gq = [c.gid(0, t, k) for t in range(F) for k in range(3) if c.sizes[c.gid(0, t, k)] > 0]
    objq = [i for i, g in enumerate(gq) if g % 3 == 0]; bgq = [i for i, g in enumerate(gq) if g % 3 == 2]
    for si, st in enumerate(msteps):
        m = np.asarray(mass[si], np.float64)
        rt = head_routes(c, m)
        for k in ('direct', 'hop1', 'hop2'):
            routes[k].append(r(rt[k], 2))
        if st in cm.STEPS:
            P = two_hop(rt)
            flat = np.argsort(-P.ravel())[:40]
            pairs[st] = [[int(a), int(h), int(b), int(g), round(float(P[a, h, b, g]), 1)]
                         for a, h, b, g in (np.unravel_index(f_, P.shape) for f_ in flat)]
            gate = m[:, :, gq][:, :, :, inp_all].sum(-1)                       # (30,12,Q)
            addr = m[:, :, gq][:, :, :, inobj].sum(-1) / np.maximum(gate, 1e-9)
            gate_h.append(r(gate.mean(2), 3))
            gate_reg.append(r(gate.mean(1), 3))                                   # (30, Q) head-mean
            addr_obj.append(r(addr[:, :, objq].mean(2), 3)); addr_bg.append(r(addr[:, :, bgq].mean(2), 3))
            L = np.log(np.maximum(gate, 1e-5)); mu = L.mean(); tot = ((L - mu) ** 2).sum()
            bh = L.mean(2, keepdims=True); q = L.mean((0, 1), keepdims=True); bo = L.mean((1, 2), keepdims=True)
            vdec.append({'step': st, 'block': round(float(((bo - mu) ** 2).sum() * 12 * len(gq) / tot), 3),
                         'blockHead': round(float(((bh - mu) ** 2).sum() * len(gq) / tot), 3),
                         'region': round(float(((q - mu) ** 2).sum() * 360 / tot), 3)})
            Ld = np.log(np.maximum(rt['direct'], 1e-3))
            vdec[-1]['directWithin'] = round(float(Ld.var(1).mean()), 2); vdec[-1]['directBetween'] = round(float(Ld.mean(1).var()), 2)
    D['routes'] = routes; D['pairs'] = pairs
    D['gate'] = {'steps': cm.STEPS, 'head': gate_h, 'region': gate_reg, 'regions': [[int(g // 3), int(g % 3)] for g in gq],
                 'addrObj': addr_obj, 'addrBg': addr_bg, 'variance': vdec}
    # check against E3M's published per-head direct route (mean over steps <= 20)
    early = [i for i, s in enumerate(msteps) if s <= 20]
    dh = np.mean([np.array(routes['direct'][i], dtype=float) for i in early], 0)
    pub = np.array(site['readout']['cases'][case]['directHeads'], dtype=float)
    D['checkDirectHeads'] = float(np.nanmax(np.abs(dh - pub)))
    # ---------- variables
    V = np.load(S / 'work' / f'vars_{case}.npz', allow_pickle=True)
    D['vars'] = {'steps': V['steps'].tolist(), 'projN': r(V['projN'], 3), 'cos': r(V['cos'], 3),
                 'attnWrite': r(V['attnWrite'], 3), 'other': r(V['other'], 3), 'rand': r(V['randProj'], 3),
                 'pr': r(V['pr'], 0), 'top10': r(V['top10'], 3), 'ucosPrev': r(V['ucosPrev'], 3)}
    # near-ring contrast projected on the input object direction (control: neighbours of the object)
    R = c.arr('residual'); vis = c.input_visible
    near = np.full((len(V['steps']), 30, F), np.nan)
    chan = {'steps': [0, 10, 30], 'scatter': {}, 'profiles': {}}
    for si, st in enumerate(V['steps'].tolist()):
        X = np.asarray(R[si], np.float64)
        for b in range(30):
            x = X[b]
            u = c.wmean(x, c.groups(1, vis, OBJ)) - c.wmean(x, c.groups(1, vis, BG)); un = np.linalg.norm(u)
            for t in range(F):
                gn, gb = c.gid(0, t, NEAR), c.gid(0, t, BG)
                if c.sizes[gn] and c.sizes[gb]: near[si, b, t] = (x[gn] - x[gb]) @ u / un / un
            if st in chan['steps']:
                bgs = x[[c.gid(v, t, BG) for v in (0, 1) for t in range(F)]]
                sd = bgs.std(0) + 1e-9
                din = u / sd
                dh_ = (c.wmean(x, c.groups(0, c.hidden, OBJ)) - c.wmean(x, c.groups(0, c.hidden, BG))) / sd
                dv = (c.wmean(x, c.groups(0, c.generated_visible, OBJ)) - c.wmean(x, c.groups(0, c.generated_visible, BG))) / sd
                key = f'{st}_{b}'
                chan['scatter'][key] = [b64i8(din, 10), b64i8(dh_, 10), b64i8(dv, 10),
                                        round(float(np.corrcoef(din, dh_)[0, 1]), 3), round(float(np.corrcoef(din, dv)[0, 1]), 3)]
                top = np.argsort(-np.abs(din))[:40]
                prof = []
                for k in top:
                    row = []
                    for v in (1, 0):
                        for t in range(F):
                            go, gb = c.gid(v, t, OBJ), c.gid(v, t, BG)
                            row.append((x[go, k] - x[gb, k]) / sd[k] if c.sizes[go] and c.sizes[gb] else np.nan)
                    prof.append([int(k), r(row, 2)])
                chan['profiles'][key] = prof
    D['vars']['near'] = r(near, 3)
    D['chan'] = chan
    # ---------- def-use of block writes (steps 0, 10, 30)
    D['defuse'] = {}
    for st in [0, 10, 30]:
        z = np.load(S / 'work' / f'defuse_{case}_s{st}.npz')
        D['defuse'][st] = {'simw': r(z['simw'], 3), 'orth': r(z['orth'], 3)}
    # ---------- ring test from the head-averaged maps (5 queries)
    M = cm.load_maps(case); inp, gen, qr, cc = cm.masks(case)
    ring = {'steps': cm.STEPS, 'object': [], 'near': []}
    gc = centroid(gen[18])
    frames = [t for t in cc['inputVisible'] if inp[t].sum() >= 20]
    for qi, name in ((0, 'object'), (1, 'near')):
        Q = qr[qi]
        for si in range(11):
            rows = []
            for b in range(30):
                v = cm.values(M[si, b, qi]).reshape(2, F, cm.H, cm.W)[1]
                acc = []
                for t in frames:
                    d = centroid(inp[t]) - gc
                    Qs = shift(Q, d); obj = inp[t]
                    tot = v[t].mean()
                    if tot <= 0: continue
                    def per(mk): return v[t][mk].mean() / tot if mk.sum() else np.nan
                    acc.append((per(Qs & ~obj), per(obj), per(Q & ~obj & ~Qs)))
                rows.append(r(np.nanmean(np.array(acc), 0) if acc else [np.nan] * 3, 2))
            ring[name].append(rows)
    D['ring'] = ring
    OUT['cases'][case] = D
    print(case, 'direct-head check vs E3M page (max abs diff):', D['checkDirectHeads'])

# frames + masks for the tile views (from the E3M page's own data)
for case in ['kept', 'lost']:
    e = site['explorer']['cases'][case]
    OUT['cases'][case]['tiles'] = {k: e[k] for k in ('inputFrames', 'generatedFrames', 'inputObject', 'generatedObject', 'queryRegion', 'queryTokens')}
OUT['queries'] = site['explorer']['queries']
OUT['e3k'] = {'summary': site['e3k']['summary'], 'hidden': site['e3k']['hidden']}
json.dump(OUT, open(S / 'work' / 'data.json', 'w'), separators=(',', ':'))
import os; print('data.json MB', os.path.getsize(S / 'work' / 'data.json') / 1e6)
