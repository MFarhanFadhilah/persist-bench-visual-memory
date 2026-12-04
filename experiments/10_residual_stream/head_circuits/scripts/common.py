import numpy as np, json, base64
import os
S = os.environ.get('CIRCUITS_WORK', '.')   # folder holding gcs/, e3m/, ref/ and work/
STEPS = [0,5,10,15,20,25,30,35,40,45,49]
QUERIES = [('object',18),('near',18),('background',18),('object',6),('object',2)]
F, H, W = 21, 30, 52
N = 2*F*H*W
DEC = 3.3
def load_maps(case):
    return np.load(f'{S}/work/maps_{case}.npy', mmap_mode='r')
LUT = np.array([0.0]+[10**(DEC*(k-1)/254) for k in range(1,256)])
def values(u8):
    return LUT[u8]
SITE = None
def site():
    global SITE
    if SITE is None: SITE = json.load(open(f'{S}/ref/site.json'))
    return SITE
def unbits(s):
    b = np.frombuffer(base64.b64decode(s), np.uint8)
    return np.unpackbits(b)[:1560].reshape(H,W).astype(bool)
def masks(case):
    c = site()['explorer']['cases'][case]
    inp = np.stack([unbits(x) for x in c['inputObject']])
    gen = np.stack([unbits(x) for x in c['generatedObject']])
    qr = np.stack([unbits(x) for x in c['queryRegion']])
    return inp, gen, qr, c
