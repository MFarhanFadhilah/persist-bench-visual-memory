import sys; sys.path.insert(0,'.')
from common import *
def centroid(m):
    r,c = np.nonzero(m); return np.array([r.mean(), c.mean()])
def shift(m, d):
    dr, dc = int(round(d[0])), int(round(d[1]))
    out = np.zeros_like(m)
    rs = slice(max(0,dr), H+min(0,dr)); rd = slice(max(0,-dr), H+min(0,-dr))
    cs = slice(max(0,dc), W+min(0,dc)); cd = slice(max(0,-dc), W+min(0,-dc))
    out[rs, cs] = m[rd, cd]
    return out
