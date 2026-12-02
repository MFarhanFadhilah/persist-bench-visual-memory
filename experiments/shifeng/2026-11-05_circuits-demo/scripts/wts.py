"""Weights of ReCamMaster (step20000.ckpt) as numpy, plus the pieces of one DiT block's self-attention that we
can rebuild from group means: timestep modulation, LayerNorm+modulate, q/k/v, the output path.
Not executed against the model: reviewed against diffsynth/models/wan_video_dit.py at fcf98bc."""
import os, numpy as np, torch
S = os.environ.get('CIRCUITS_WORK', '.')
CK = f'{S}/weights/step20000.ckpt'
_ck = None
def ck():
    global _ck
    if _ck is None: _ck = torch.load(CK, map_location='cpu', weights_only=True, mmap=True)
    return _ck
_cache = {}
def W(k):
    if k not in _cache: _cache[k] = ck()[k].float().numpy()
    return _cache[k]
D, NH, HD = 1536, 12, 128
silu = lambda x: x / (1 + np.exp(-x))

def sinus(t, dim=256):
    half = dim // 2
    a = t * np.power(10000.0, -np.arange(half) / half)
    return np.concatenate([np.cos(a), np.sin(a)])

def tmod(t):
    e = sinus(t)
    h = silu(W('time_embedding.0.weight') @ e + W('time_embedding.0.bias'))
    h = W('time_embedding.2.weight') @ h + W('time_embedding.2.bias')
    m = W('time_projection.1.weight') @ silu(h) + W('time_projection.1.bias')
    return m.reshape(6, D)

def timestep(i, n=50, shift=5.0):
    """flow-matching timestep of denoising step i (extra_one_step=True, sigma_min=0): TODO: verify against the pipeline"""
    s = np.linspace(1.0, 0.0, n + 1)[:-1][i]
    return shift * s / (1 + (shift - 1) * s) * 1000

def mod(b, t):
    m = W(f'blocks.{b}.modulation').reshape(6, D) + tmod(t)
    return m[0], m[1], m[2]          # shift_msa, scale_msa, gate_msa

def ln(x):
    x = np.asarray(x, np.float64)
    return (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-6)

def rms(x, w, eps=1e-6):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w

def attn_input(b, x, t):
    sh, sc, gt = mod(b, t)
    return ln(x) * (1 + sc) + sh, gt

def qkv(b, ix):
    p = f'blocks.{b}.self_attn.'
    q = rms(ix @ W(p + 'q.weight').T + W(p + 'q.bias'), W(p + 'norm_q.weight'))
    k = rms(ix @ W(p + 'k.weight').T + W(p + 'k.bias'), W(p + 'norm_k.weight'))
    v = ix @ W(p + 'v.weight').T + W(p + 'v.bias')
    return q, k, v           # (..., 1536) each; head h is channels h*128:(h+1)*128

def out_matrix(b, h):
    """(1536, 128): projector . o restricted to head h (no gate, no bias)"""
    p = f'blocks.{b}.self_attn.'
    return W(f'blocks.{b}.projector.weight') @ W(p + 'o.weight')[:, h * HD:(h + 1) * HD]

# ---- RoPE at group centroids (3D: frame 22 pairs, row 21, col 21); frames of the input video are offset by 21
def rope_pairs(pos_f, pos_h, pos_w):
    def om(dim): return 1.0 / np.power(10000.0, np.arange(0, dim, 2)[: dim // 2] / dim)
    angs = np.concatenate([np.outer(pos_f, om(44)), np.outer(pos_h, om(42)), np.outer(pos_w, om(42))], axis=1)   # (n, 64)
    return np.cos(angs), np.sin(angs)

def rope(x, cos, sin):
    """x (n, 1536) -> rotated; per head the 128 channels are 64 (real, imag) pairs"""
    n = x.shape[0]
    xh = x.reshape(n, NH, 64, 2)
    re, im = xh[..., 0], xh[..., 1]
    c, s = cos[:, None, :], sin[:, None, :]
    return np.stack([re * c - im * s, re * s + im * c], axis=-1).reshape(n, D)
