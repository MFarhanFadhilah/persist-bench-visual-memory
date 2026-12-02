"""Gate (share of attention on the input video) and address (share of that on the input object), per head and region."""
import sys; sys.path.insert(0,'.')
from clip import *
for case in ['kept','lost']:
    c = Clip(case); mass = c.arr('mass'); steps = c.steps['masses']
    inp_all = [c.gid(1,t,k) for t in range(F) for k in range(3) if c.sizes[c.gid(1,t,k)]>0]
    inobj = c.groups(1, c.input_visible, OBJ)
    gq = [c.gid(0,t,k) for t in range(F) for k in range(3) if c.sizes[c.gid(0,t,k)]>0]
    for st in [0,10,30]:
        m = np.asarray(mass[steps.index(st)], np.float64)       # (30,12,126,126)
        gate = m[:,:,gq][:,:,:,inp_all].sum(-1)                   # (30,12,Q)
        addr = m[:,:,gq][:,:,:,inobj].sum(-1) / np.maximum(gate,1e-9)
        L = np.log(np.maximum(gate,1e-5))
        mu = L.mean(); bh = L.mean(2, keepdims=True); q = L.mean((0,1), keepdims=True)
        tot = ((L-mu)**2).sum()
        b_only = L.mean((1,2),keepdims=True)
        print(case, st, f'log-gate variance explained: block {((b_only-mu)**2).sum()*12*len(gq)/tot:.3f}  block x head {((bh-mu)**2).sum()*len(gq)/tot:.3f}  region {((q-mu)**2).sum()*360/tot:.3f}  residual {((L-bh-q+mu)**2).sum()/tot:.3f}')
        # address: variance across regions vs heads, for object vs background regions
        objq = [i for i,g in enumerate(gq) if g%3==0]; bgq=[i for i,g in enumerate(gq) if g%3==2]
        a18 = addr[18]
        print('    block 18 address (object regions, mean over frames) by head', np.round(a18[:,objq].mean(1),2))
        print('    block 18 address (background regions)                  ', np.round(a18[:,bgq].mean(1),3))
        print('    block 18 gate (object regions)  by head', np.round(gate[18][:,objq].mean(1),2))
        print('    block 18 gate (background)      by head', np.round(gate[18][:,bgq].mean(1),2))
