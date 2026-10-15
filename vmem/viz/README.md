# viz/ — Shifeng

Attention overlays and comparison panels, built from the per-clip
`logs.npz` bundles (no GPU needed):

| key | shape | meaning |
|---|---|---|
| `attn_steps`, `attn_blocks` | (S,), (B,) | which denoising steps / DiT blocks were logged |
| `attn_query_frames` | (G,) | target latent frames that have query tokens |
| `attn_frame_mass` | (S, B, heads, G, 42) | attention mass from queries in target frame g to each latent frame (0–20 target, 21–41 source), averaged over queries |
| `attn_object_mass` | (S, B, heads, G, 21) | mass on source-object tokens per source latent frame (only with a source mask) |
| `attn_query_idx`, `attn_query_frame` | (Q,) | the query token indices and their latent frame |
| `tweedie_steps`, `tweedie_x0` | (n,), (n, 16, 21, 60, 104) | clean-latent estimates x0 = x_t − σ·v |

Latent frame k covers video frames {0} for k = 0 and 4k−3 … 4k otherwise.
