"""Head-level routes from the per-head group-to-group attention (attn_groups_mass / value_mass)."""
import sys; sys.path.insert(0, '.')
import numpy as np
from clip import Clip, OBJ, NEAR, BG, F, S

def head_routes(c, m):
    """m: (blocks, heads, G, G) for one step. Enrichments (x the key set's share of tokens)."""
    tot = c.sizes.sum()
    inobj = c.groups(1, c.input_visible, OBJ)
    hid = c.groups(0, c.hidden, OBJ)
    hidbg = c.groups(0, c.hidden, BG)
    gv = c.generated_visible
    sh_in = c.sizes[inobj].sum() / tot
    # direct: hidden object -> input object (mean over hidden query groups)
    direct = np.nanmean(m[:, :, hid][:, :, :, inobj].sum(-1), -1) / sh_in
    direct_bg = np.nanmean(m[:, :, hidbg][:, :, :, inobj].sum(-1), -1) / sh_in
    # hop1 per visible generated frame t: gen obj t -> input object
    g_t = [c.gid(0, t, OBJ) for t in gv]
    hop1_t = m[:, :, g_t][:, :, :, inobj].sum(-1)                       # (b, h, T)
    # hop2 per t: hidden object -> gen obj t
    hop2_t = np.nanmean(m[:, :, hid][:, :, :, g_t], 2)                  # (b, h, T)
    sh_t = c.sizes[g_t] / tot
    hop1 = hop1_t.mean(-1) / sh_in
    hop2 = (hop2_t.sum(-1)) / sh_t.sum()
    return dict(direct=direct, direct_bg=direct_bg, hop1=hop1, hop2=hop2, hop1_t=hop1_t, hop2_t=hop2_t,
                sh_in=sh_in, sh_t=sh_t)

def two_hop(r):
    """Path strength for every (b1,h1) -> (b2,h2), b1 < b2, against uniform attention at both hops."""
    h1 = r['hop1_t']; h2 = r['hop2_t']                                    # (B, H, T)
    B, H, T = h1.shape
    P = np.einsum('aht,bgt->ahbg', h1, h2)                               # (B1,H1,B2,H2)
    base = (r['sh_in'] * r['sh_t']).sum()
    P = P / base
    mask = np.arange(B)[:, None] < np.arange(B)[None, :]
    P = P * mask[:, None, :, None]
    return P

if __name__ == '__main__':
    case = sys.argv[1]
    c = Clip(case)
    mass = c.arr('mass'); steps = c.steps['masses']
    print(case, 'mass shape', mass.shape, 'steps', steps)
    res = {}
    for st in [0, 10, 30]:
        si = steps.index(st)
        m = np.asarray(mass[si], np.float64)
        r = head_routes(c, m)
        print(f'step {st}: direct by block (head mean)', np.round(np.nanmean(r['direct'], 1), 1))
        b = 18
        print(f'   block 18 heads direct', np.round(r['direct'][b], 1))
        print(f'   block 18 heads hop1  ', np.round(r['hop1'][b], 1))
        print(f'   block 18 heads hop2  ', np.round(r['hop2'][b], 1))
        P = two_hop(r)
        flat = np.argsort(-P.ravel())[:12]
        print('   top two-hop head pairs:')
        for f_ in flat:
            a, h, bb, g = np.unravel_index(f_, P.shape)
            print(f'     {a}.{h} -> {bb}.{g}: {P[a,h,bb,g]:.0f}x  (hop1 {r["hop1"][a,h]:.1f}, hop2 {r["hop2"][bb,g]:.1f})')
        # how polysemantic are blocks? variance of log direct across heads within block vs across blocks
        L = np.log(np.maximum(r['direct'], 1e-3))
        within = L.var(1).mean(); between = L.mean(1).var()
        print(f'   log-direct variance: between blocks {between:.2f}, within blocks (across heads) {within:.2f}')
