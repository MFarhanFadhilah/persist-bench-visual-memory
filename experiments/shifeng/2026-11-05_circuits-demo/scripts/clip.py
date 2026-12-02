"""Minimal reader for the E3M clip folders (layout: vmem/models/attention_groups.py on model/e3m-attention-maps)."""
import numpy as np, json
from pathlib import Path
import os
S = Path(os.environ.get('CIRCUITS_WORK', '.'))   # folder holding gcs/, e3m/, ref/ and work/
OBJ, NEAR, BG = 0, 1, 2
F = 21
class Clip:
    def __init__(self, case):
        self.case = case
        self.path = S / 'gcs' / case
        z = np.load(self.path / 'logs.npz')
        self.z = z
        self.sizes = z['attn_groups_sizes'].astype(np.int64)
        self.token_group = z['attn_groups_token_group'].astype(np.int64)
        self.hidden = [int(g)//3 for g in z['attn_groups_head_map_groups']]
        self.steps = {c: [int(s) for s in z[f'attn_groups_{c}_steps']] for c in ('masses','maps','head_maps','states') if f'attn_groups_{c}_steps' in z.files}
        self.blocks = {c: [int(s) for s in z[f'attn_groups_{c}_blocks']] for c in ('masses','maps','head_maps','states') if f'attn_groups_{c}_blocks' in z.files}
    def gid(self, video, frame, kind): return (video*F + frame)*3 + kind
    def arr(self, name): return np.load(self.path / f'attn_groups_{name}.npy', mmap_mode='r')
    @property
    def input_visible(self): return [t for t in range(F) if self.sizes[self.gid(1,t,OBJ)] > 0]
    @property
    def generated_visible(self): return [f for f in self.input_visible if f not in self.hidden and self.sizes[self.gid(0,f,OBJ)]>0]
    def groups(self, video, frames, kind): return [self.gid(video,f,kind) for f in frames if self.sizes[self.gid(video,f,kind)]>0]
    def wmean(self, x, groups):
        w = self.sizes[groups].astype(np.float64)
        return (np.asarray(x[..., groups, :], np.float64) * w[:, None]).sum(-2) / w.sum()
