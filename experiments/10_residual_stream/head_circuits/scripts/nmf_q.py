import sys, time; sys.path.insert(0,'.')
from geom import *
from sklearn.decomposition import NMF
case = sys.argv[1]; K = int(sys.argv[2]); qi = int(sys.argv[3])
M = load_maps(case); inp, gen, qr, c = masks(case)
X = np.stack([(values(M[si,b,qi]).astype(np.float32)/N).reshape(-1) for si in range(11) for b in range(30)])
Xs = np.sqrt(X)
model = NMF(n_components=K, init='nndsvda', max_iter=600, random_state=0, tol=1e-5)
Wt = model.fit_transform(Xs); Hc = model.components_
R = Wt@Hc
ev = 1 - ((Xs-R)**2).sum(1)/((Xs-Xs.mean(1,keepdims=True))**2).sum(1)
print(case, QUERIES[qi], 'K', K, 'rel err', model.reconstruction_err_/np.linalg.norm(Xs), 'median R2 per map', np.median(ev))
np.savez_compressed(f'{S}/work/nmfq_{case}_K{K}_q{qi}.npz', W=Wt, H=Hc)
inpm = inp.reshape(F,-1); genm = gen.reshape(F,-1); Q = qr[qi].reshape(-1); f = QUERIES[qi][1]
Wb = Wt.reshape(11,30,K)
for k in range(K):
    h = Hc[k].reshape(2,F,H*W)**2; h = h/h.sum()
    own = h[0,f].sum()
    print(f'atom {k}: input {h[1].sum():.2f} inObj {(h[1]*inpm).sum():.2f} genOwnFrame {own:.2f} genObjOther {(h[0]*genm).sum()-(h[0,f]*genm[f]).sum():.2f} inOwnSpot {(h[1]*Q).sum():.2f}')
    print('   input frames', np.round(h[1].sum(1)/max(h[1].sum(),1e-9),2)[:16])
    print('   step10 block loadings', np.round(Wb[2,:,k]/Wb[2].sum(1),2))
