"""Def-use of each block's attention write: is the direction it writes kept downstream, in the input object and in the hidden object?"""
import sys; sys.path.insert(0,'.')
from clip import *
def cos(a,b): return float(a@b/np.linalg.norm(a)/np.linalg.norm(b))
def run(case, st, verbose=True):
    c = Clip(case); R = c.arr('residual'); Wr = c.arr('attention_write'); steps=c.steps['states']
    si=steps.index(st); X=np.asarray(R[si],np.float64); A=np.asarray(Wr[si],np.float64)
    allf=range(21); hid=c.hidden; gv=c.generated_visible
    con = lambda M, v, fr: c.wmean(M, c.groups(v,fr,OBJ)) - c.wmean(M, c.groups(v,fr,BG))
    out = {}
    simw = []; orth = []; keep_in = np.zeros((30,30)); keep_hid = np.zeros((30,30)); keep_vis=np.zeros((30,30))
    for b in range(30):
        w_in = con(A[b],1,allf); w_hid = con(A[b],0,hid)
        simw.append(cos(w_hid,w_in))
        r_prev = con(X[b-1],1,allf) if b>0 else None
        orth.append(cos(w_in, r_prev) if b>0 else np.nan)
        wh = w_in/np.linalg.norm(w_in)
        for b2 in range(30):
            keep_in[b,b2] = con(X[b2],1,allf) @ wh / np.linalg.norm(w_in)
            keep_hid[b,b2] = con(X[b2],0,hid) @ wh / np.linalg.norm(w_in)
            keep_vis[b,b2] = con(X[b2],0,gv) @ wh / np.linalg.norm(w_in)
    out.update(simw=np.array(simw), orth=np.array(orth), keep_in=keep_in, keep_hid=keep_hid, keep_vis=keep_vis)
    if verbose:
        print(case, 'step', st)
        print(' write similarity hidden vs input, by block:', np.round(simw,2))
        print(' cos(write_b, existing residual obj dir at b-1):', np.round(orth,2))
        for b in [13,15,18,22,24]:
            print(f'  write b{b}: input-obj residual along it  b-1..b+6:', np.round(keep_in[b,b-1:b+7],2), '| hidden:', np.round(keep_hid[b,b-1:b+7],2))
    return out
if __name__=='__main__':
    for st in [0,10,30]:
        o = run(sys.argv[1], st)
        np.savez_compressed(S/'work'/f'defuse_{sys.argv[1]}_s{st}.npz', **o)
