import base64, gzip, numpy as np, sys, os
S = sys.argv[1]
STEPS = [0,5,10,15,20,25,30,35,40,45,49]
for case in ["kept","lost"]:
    arr = np.zeros((len(STEPS),30,5,42,1560), np.uint8)
    for i,st in enumerate(STEPS):
        raw = open(f"{S}/e3m/maps/{case}_s{st:02d}.txt").read().strip()
        b = gzip.decompress(base64.b64decode(raw))
        assert len(b) == 30*5*42*1560, len(b)
        arr[i] = np.frombuffer(b, np.uint8).reshape(30,5,42,1560)
    np.save(f"{S}/work/maps_{case}.npy", arr)
    print(case, arr.shape, (arr>0).mean())
