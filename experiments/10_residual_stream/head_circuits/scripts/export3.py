"""Gate variance split into head, frame-within-head and kind-within-(head, frame); appended to data.json."""
import sys, json; sys.path.insert(0, '.')
import numpy as np
from clip import Clip, OBJ, NEAR, BG, F, S
import common as cm
d = json.load(open(S / 'work' / 'data.json'))
for case in ['kept', 'lost']:
    c = Clip(case); mass = c.arr('mass'); steps = c.steps['masses']
    inp_all = [c.gid(1, t, k) for t in range(F) for k in range(3) if c.sizes[c.gid(1, t, k)] > 0]
    inobj = c.groups(1, c.input_visible, OBJ)
    frames = [t for t in range(F) if all(c.sizes[c.gid(0, t, k)] > 0 for k in range(3))]
    gq = np.array([[c.gid(0, t, k) for k in range(3)] for t in frames])          # (T, 3)
    out = []
    for st in cm.STEPS:
        m = np.asarray(mass[steps.index(st)], np.float64)
        gate = m[:, :, gq.ravel()][:, :, :, inp_all].sum(-1).reshape(30, 12, len(frames), 3)
        L = np.log(np.maximum(gate, 1e-5)); mu = L.mean(); tot = ((L - mu) ** 2).sum()
        hm = L.mean((2, 3), keepdims=True); hf = L.mean(3, keepdims=True)
        head = ((hm - mu) ** 2).sum() * len(frames) * 3 / tot
        frame = ((hf - hm) ** 2).sum() * 3 / tot
        kind = ((L - hf) ** 2).sum() / tot
        addr = m[:, :, gq.ravel()][:, :, :, inobj].sum(-1).reshape(30, 12, len(frames), 3) / np.maximum(gate, 1e-9)
        A = np.log(np.maximum(addr, 1e-4)); amu = A.mean(); atot = ((A - amu) ** 2).sum()
        ahf = A.mean(3, keepdims=True); akind = ((A - ahf) ** 2).sum() / atot
        out.append({'step': st, 'head': round(float(head), 3), 'frame': round(float(frame), 3), 'kind': round(float(kind), 3), 'addrKind': round(float(akind), 3)})
    d['cases'][case]['gate']['split'] = out
    print(case, [(o['step'], o['head'], o['frame'], o['kind'], o['addrKind']) for o in out])
json.dump(d, open(S / 'work' / 'data.json', 'w'), separators=(',', ':'))
