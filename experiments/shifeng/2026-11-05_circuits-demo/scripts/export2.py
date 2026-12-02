"""Per head x per region gate and address (steps 0, 10, 30), appended to data.json as uint8 base64."""
import sys, json, base64; sys.path.insert(0, '.')
import numpy as np
from clip import Clip, OBJ, NEAR, BG, F, S
d = json.load(open(S / 'work' / 'data.json'))
for case in ['kept', 'lost']:
    c = Clip(case); mass = c.arr('mass'); steps = c.steps['masses']
    inp_all = [c.gid(1, t, k) for t in range(F) for k in range(3) if c.sizes[c.gid(1, t, k)] > 0]
    inobj = c.groups(1, c.input_visible, OBJ)
    gq = [c.gid(0, t, k) for t in range(F) for k in range(3) if c.sizes[c.gid(0, t, k)] > 0]
    out = {'steps': [0, 10, 30], 'regions': [[g // 3, g % 3] for g in gq], 'gate': {}, 'addr': {}}
    for st in out['steps']:
        m = np.asarray(mass[steps.index(st)], np.float64)
        gate = m[:, :, gq][:, :, :, inp_all].sum(-1)
        addr = m[:, :, gq][:, :, :, inobj].sum(-1) / np.maximum(gate, 1e-9)
        out['gate'][st] = base64.b64encode(np.clip(np.round(gate * 250), 0, 250).astype(np.uint8).tobytes()).decode()
        out['addr'][st] = base64.b64encode(np.clip(np.round(addr * 250), 0, 250).astype(np.uint8).tobytes()).decode()
    d['cases'][case]['headRegion'] = out
json.dump(d, open(S / 'work' / 'data.json', 'w'), separators=(',', ':'))
import os; print('MB', os.path.getsize(S / 'work' / 'data.json') / 1e6)
