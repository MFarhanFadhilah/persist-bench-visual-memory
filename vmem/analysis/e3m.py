"""E3M: reading the group-level attention and states of a clip ReCamMaster keeps and one it loses.

    python -m vmem.analysis.e3m --kept <clip folder> --lost <clip folder> --out <folder>

A clip folder is ``<persist_root>/outputs/E3M/baseline/<uid>_s<seed>/`` as ``vmem.experiments.run`` wrote it:
``logs.npz`` (the index) and the ``attn_groups_*.npy`` arrays described in
:mod:`vmem.models.attention_groups`. Everything here reads them through memory maps, one step at a time.

What is computed (``prereg/E3M.md``, amendments 1-3):

0. **Primary outcome.** :func:`retrieval_ratio` *R* (head-averaged mass from the generated object groups of the
   hidden frames to the input object groups, over the same from the generated background groups of the hidden
   frames), :func:`position_matched_ratio` *P* (amendment 3), and :func:`retrieving_blocks`, the decision rule.
1. **Backward tracing.** :func:`rollout`: the group-level attention rollout through the 30 blocks of one step
   (``0.5 A + 0.5 I`` per block, rows renormalised), read from the hidden-frame object rows; and
   :func:`settling`, how far the clean-video estimate still is from its final value at each step, in the
   hidden-frame object region and in their background (a curve; no threshold is applied).
2. **Paths.** :func:`path_strengths`: per block and head, the direct path (input object -> generated hidden
   object) and the two hops of the within-video path (input object -> generated visible object, generated
   visible object -> generated hidden object), as enrichment over the key set's share of all tokens.
3. **Weak, misplaced or empty.** :func:`localization`: enrichment of the input object, near ring and background
   for the generated object queries of the hidden frames and, as the within-case control, of the visible ones.
4. **States.** :func:`state_similarity`: centred cosine between the generated object's group-mean state and the
   input object's, across depth, with the generated background as the baseline.

Two clips: everything is descriptive. Group means treat a group's tokens as exchangeable; the rollout's 0.5
residual weight is the usual heuristic, not a measured share.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

OBJECT, NEAR, BACKGROUND = 0, 1, 2
KINDS = ("object", "near", "background")
DECISION_STEPS = (0, 5, 10, 15, 20)


# ----------------------------------------------------------------- a clip
@dataclass
class Clip:
    """The index of one clip's group logs and memory maps of its arrays."""

    path: Path
    token_group: np.ndarray     # (2 * frames * height * width,) group id of every token
    sizes: np.ndarray           # (6 * frames,) tokens per group
    frames: int
    height: int
    width: int
    hidden: list[int]           # generated latent frames out of the input's view, with object tokens
    steps: dict[str, list[int]]
    blocks: dict[str, list[int]]

    @classmethod
    def load(cls, path: str | Path, grid: tuple[int, int] | None = None) -> Clip:
        """``grid`` = (latent height, width) lets a reader that needs no maps skip ``attn_groups_maps.npy``
        (2.7 GB per clip); without it the grid is read from the maps' shape (``key_maps`` when a clip, like E3R's,
        saved only those)."""
        path = Path(path)
        with np.load(path / "logs.npz") as z:
            token_group = z["attn_groups_token_group"].astype(np.int64)
            sizes = z["attn_groups_sizes"].astype(np.int64)
            hidden = [int(g) // 3 for g in z["attn_groups_head_map_groups"]]
            parts = [c for c in ("masses", "maps", "head_maps", "states", "key_maps")
                     if f"attn_groups_{c}_steps" in z.files]
            steps = {c: [int(s) for s in z[f"attn_groups_{c}_steps"]] for c in parts}
            blocks = {c: [int(b) for b in z[f"attn_groups_{c}_blocks"]] for c in parts
                      if f"attn_groups_{c}_blocks" in z.files}
            unwritten = [c for c in parts if f"attn_groups_{c}_written" in z.files
                         and not z[f"attn_groups_{c}_written"].all()]
        if unwritten:
            raise ValueError(f"{path}: {unwritten} have (step, block) cells that were never written")
        frames = len(sizes) // 6
        if grid is None:
            maps = next((path / f"attn_groups_{name}.npy" for name in ("maps", "key_maps")
                         if (path / f"attn_groups_{name}.npy").exists()), None)     # E3R saves only key_maps
            if maps is None:
                raise ValueError(f"{path}: no attn_groups_maps.npy or attn_groups_key_maps.npy; pass grid=(h, w)")
            grid = np.load(maps, mmap_mode="r").shape[-2:]
        height, width = grid
        if len(token_group) != 2 * frames * height * width:
            raise ValueError(f"{path}: grid {tuple(grid)} does not match {len(token_group)} tokens "
                             f"over {frames} frames")
        return cls(path, token_group, sizes, frames, int(height), int(width), hidden, steps, blocks)

    def gid(self, video: int, frame: int, kind: int) -> int:
        """Group id: generated video 0, input video 1 (vmem.data.tokens.token_groups)."""
        return (video * self.frames + frame) * 3 + kind

    def array(self, name: str) -> np.ndarray:
        return np.load(self.path / f"attn_groups_{name}.npy", mmap_mode="r")

    def tweedie(self) -> tuple[list[int], np.ndarray]:
        with np.load(self.path / "logs.npz") as z:
            return [int(s) for s in z["tweedie_steps"]], z["tweedie_x0"]

    @property
    def input_visible(self) -> list[int]:
        """Input frames that show the object."""
        return [t for t in range(self.frames) if self.sizes[self.gid(1, t, OBJECT)] > 0]

    @property
    def generated_visible(self) -> list[int]:
        """Frames the input shows the object in, where the generated object has tokens: the control frames."""
        return [f for f in self.input_visible if f not in self.hidden and self.sizes[self.gid(0, f, OBJECT)] > 0]

    def groups(self, video: int, frames, kind: int) -> list[int]:
        return [self.gid(video, f, kind) for f in frames if self.sizes[self.gid(video, f, kind)] > 0]

    def share(self, groups: list[int]) -> float:
        """The key set's share of all tokens: the mass a uniform attention would give it."""
        return float(self.sizes[groups].sum() / self.sizes.sum())

    def object_grids(self) -> tuple[np.ndarray, np.ndarray]:
        """(generated, input) object token grids, each (frames, height, width) bool."""
        tg = self.token_group.reshape(2, self.frames, self.height, self.width)
        ids = np.arange(self.frames)[:, None, None] * 3
        return tg[0] == ids, tg[1] == ids + 3 * self.frames


def _rows(m: np.ndarray, query: list[int], keys: list[int]) -> np.ndarray:
    """Mass from each query group to the key set, (..., len(query)); NaN where a query group is empty."""
    return m[..., query, :][..., keys].sum(-1)


# ----------------------------------------------------------------- 0. primary outcome
def retrieval_ratio(mass: np.ndarray, clip: Clip) -> np.ndarray:
    """*R* per block for one step; ``mass`` is (blocks, heads, G, G). Head-averaged, as registered.

    The key set is every input frame whose object group has tokens ("the visible frames"). A latent frame that
    is hidden by the official labels can still show a sliver of the object in the input (lost case, frame 15:
    25 tokens); it is kept, as the input does show the object there (effect on R measured <= 0.05)."""
    m = mass.mean(axis=1)
    keys = clip.groups(1, range(clip.frames), OBJECT)
    obj = _rows(m, [clip.gid(0, f, OBJECT) for f in clip.hidden], keys)
    bg = _rows(m, [clip.gid(0, f, BACKGROUND) for f in clip.hidden], keys)
    return np.nanmean(obj, -1) / np.nanmean(bg, -1)


def position_matched_ratio(maps: np.ndarray, clip: Clip) -> float:
    """*P* for one step and block; ``maps`` is (generated groups, 2 * frames, height, width).

    Over the input tokens at positions the hidden-frame generated object covers, where the input object is
    present in some frames and absent in others: mean attention where it is present / where it is absent.
    """
    gen_obj, inp_obj = clip.object_grids()
    comes_and_goes = inp_obj.any(0) & ~inp_obj.all(0)
    sums, counts = np.zeros(2), np.zeros(2)
    for f in clip.hidden:
        spot = gen_obj[f] & comes_and_goes
        if not spot.any():
            continue
        att = np.asarray(maps[clip.gid(0, f, OBJECT), clip.frames:], dtype=np.float64)
        for i, present in enumerate((inp_obj, ~inp_obj)):
            sel = spot[None] & present
            sums[i] += att[sel].sum()
            counts[i] += sel.sum()
    if not counts.all():
        return float("nan")
    return float((sums[0] / counts[0]) / (sums[1] / counts[1]))


def retrieving_blocks(r_kept: np.ndarray, p_kept: np.ndarray, r_lost: np.ndarray, blocks=None) -> pd.DataFrame:
    """The decision rule (amendment 3) from (decision steps, blocks) arrays.

    ``steps_met`` counts the steps where the kept case has R >= 2 and P > 1 and the lost case's R is lower;
    a block is retrieving at 3 or more. ``strict`` also needs the lost R lower at every step the kept case meets.
    """
    kept_ok = (r_kept >= 2) & (p_kept > 1)
    met = kept_ok & (r_lost < r_kept)
    strict = (kept_ok.sum(0) >= 3) & ~(kept_ok & ~(r_lost < r_kept)).any(0)
    blocks = np.arange(r_kept.shape[1]) if blocks is None else np.asarray(blocks)
    return pd.DataFrame({"block": blocks, "kept_steps": kept_ok.sum(0),
                         "steps_met": met.sum(0), "retrieving": met.sum(0) >= 3, "strict": strict})


# ----------------------------------------------------------------- 1. backward tracing
def rollout(mass: np.ndarray, residual: float = 0.5) -> np.ndarray:
    """Group-level attention rollout of one step, (G, G): row = query group after the last block, column =
    key group at the input of block 0. ``mass`` is (blocks, heads, G, G); empty query groups become identity.

    Each block's head-averaged rows are made distributions before the residual is mixed in, so value-weighted
    masses (whose rows sum to the mean value norm, not 1) get the same ``residual`` weight as attention."""
    g = mass.shape[-1]
    out = np.eye(g)
    eye = np.eye(g)
    for block in mass:
        a = np.nan_to_num(np.asarray(block, dtype=np.float64).mean(0))
        total = a.sum(1, keepdims=True)
        a = np.divide(a, total, out=np.zeros_like(a), where=total > 0)
        a = residual * eye + (1 - residual) * a
        a /= a.sum(1, keepdims=True)
        out = a @ out
    return out


def rollout_shares(roll: np.ndarray, clip: Clip) -> dict[str, float]:
    """Where the hidden-frame generated object's rollout row ends up, averaged over the hidden frames."""
    row = roll[[clip.gid(0, f, OBJECT) for f in clip.hidden]].mean(0)
    every = range(clip.frames)
    sets = {"input_object": clip.groups(1, every, OBJECT), "input_near": clip.groups(1, every, NEAR),
            "input_background": clip.groups(1, every, BACKGROUND),
            "generated_visible_object": clip.groups(0, clip.generated_visible, OBJECT),
            "generated_hidden_object": clip.groups(0, clip.hidden, OBJECT)}
    shares = {k: float(row[v].sum()) for k, v in sets.items()}
    shares["generated_other"] = 1.0 - sum(shares.values())
    return shares


def settling(x0: np.ndarray, clip: Clip) -> pd.DataFrame:
    """Per step, the relative distance of the clean-video estimate from the final one, in the hidden frames'
    generated object region and in their background. ``x0`` is (steps, channels, frames, 2h, 2w)."""
    gen_obj, _ = clip.object_grids()
    tg = clip.token_group.reshape(2, clip.frames, clip.height, clip.width)[0]
    background = tg == (np.arange(clip.frames)[:, None, None] * 3 + BACKGROUND)
    final = np.asarray(x0[-1], dtype=np.float64)
    rows = []
    for i in range(len(x0)):
        x = np.asarray(x0[i], dtype=np.float64)
        row = {"index": i}
        for name, grid in (("object", gen_obj), ("background", background)):
            m = np.zeros_like(grid)
            m[clip.hidden] = grid[clip.hidden]
            m = m.repeat(2, axis=1).repeat(2, axis=2)            # token grid -> latent grid (patch 1 x 2 x 2)
            row[name] = float(np.linalg.norm((x - final)[:, m]) / np.linalg.norm(final[:, m]))
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- 2. paths
def path_strengths(mass: np.ndarray, clip: Clip) -> dict[str, np.ndarray]:
    """(blocks, heads) enrichment over uniform for one step: ``direct`` (generated hidden object reads the
    input object), ``hop1`` (generated visible object reads the input object), ``hop2`` (generated hidden
    object reads the generated visible object)."""
    inp = clip.groups(1, range(clip.frames), OBJECT)
    vis = clip.groups(0, clip.generated_visible, OBJECT)
    hid = [clip.gid(0, f, OBJECT) for f in clip.hidden]
    return {"direct": np.nanmean(_rows(mass, hid, inp), -1) / clip.share(inp),
            "hop1": np.nanmean(_rows(mass, vis, inp), -1) / clip.share(inp),
            "hop2": np.nanmean(_rows(mass, hid, vis), -1) / clip.share(vis)}


# ----------------------------------------------------------------- 3. weak, misplaced or empty
def localization(mass: np.ndarray, clip: Clip) -> pd.DataFrame:
    """Per block, head-averaged enrichment of each input region (object, near, background) for the generated
    object queries of the hidden frames and of the visible frames (the control)."""
    m = mass.mean(axis=1)
    every = range(clip.frames)
    out = {"block": np.arange(m.shape[0])}
    for frames_name, frames in (("hidden", clip.hidden), ("visible", clip.generated_visible)):
        query = [clip.gid(0, f, OBJECT) for f in frames]
        for kind in (OBJECT, NEAR, BACKGROUND):
            keys = clip.groups(1, every, kind)
            out[f"{frames_name}_{KINDS[kind]}"] = np.nanmean(_rows(m, query, keys), -1) / clip.share(keys)
    return pd.DataFrame(out)


# ----------------------------------------------------------------- 4. states
def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def state_similarity(states: np.ndarray, clip: Clip) -> pd.DataFrame:
    """Per block, centred cosine to the input object's mean state; ``states`` is (blocks, G, width).

    Centred on the unweighted mean of the non-empty groups; each side is the size-weighted mean of its groups.
    """
    valid = np.flatnonzero(clip.sizes > 0)

    def mean(x: np.ndarray, groups: list[int]) -> np.ndarray:
        w = clip.sizes[groups].astype(np.float64)
        return (x[groups] * w[:, None]).sum(0) / w.sum()

    rows = []
    for b, s in enumerate(states):
        x = np.asarray(s, dtype=np.float64)
        x = x - x[valid].mean(0)
        target = mean(x, clip.groups(1, range(clip.frames), OBJECT))
        rows.append({"block": b,
                     "hidden_object": _cos(mean(x, clip.groups(0, clip.hidden, OBJECT)), target),
                     "hidden_background": _cos(mean(x, clip.groups(0, clip.hidden, BACKGROUND)), target),
                     "visible_object": _cos(mean(x, clip.groups(0, clip.generated_visible, OBJECT)), target)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- the whole analysis
def analyse(clips: dict[str, Clip], out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"cases": {name: {"uid": c.path.name, "hidden": c.hidden, "input_visible": c.input_visible,
                                      "generated_visible": c.generated_visible} for name, c in clips.items()}}
    primary, local, states, roll, paths, settle = [], [], [], [], [], []
    for name, c in clips.items():
        mass, value_mass, maps = c.array("mass"), c.array("value_mass"), c.array("maps")
        # arrays hold the selected blocks in order; label rows with the block numbers, not array positions
        label = {k: c.blocks.get(k, list(range(n))) for k, n in
                 (("masses", mass.shape[1]), ("maps", maps.shape[1]), ("states", c.array("residual").shape[1]))}
        for i, step in enumerate(c.steps["masses"]):
            m = np.asarray(mass[i], dtype=np.float64)
            for b, r in zip(label["masses"], retrieval_ratio(m, c)):
                primary.append({"case": name, "step": step, "block": b, "R": r})
            for kind, arr in (("attention", m), ("value_weighted", np.asarray(value_mass[i], dtype=np.float64))):
                roll.append({"case": name, "step": step, "weights": kind, **rollout_shares(rollout(arr), c)})
            for path, e in path_strengths(m, c).items():
                paths.extend({"case": name, "step": step, "block": label["masses"][j], "head": h, "path": path,
                              "enrichment": e[j, h]} for j in range(e.shape[0]) for h in range(e.shape[1]))
            loc = localization(m, c)
            loc["block"] = label["masses"]
            local.extend({"case": name, "step": step, **row} for row in loc.to_dict("records"))
        for i, step in enumerate(c.steps["maps"]):
            for j, b in enumerate(label["maps"]):
                primary.append({"case": name, "step": step, "block": b, "P": position_matched_ratio(maps[i, j], c)})
        for comp in ("residual", "attention_write"):
            arr = c.array(comp)
            for i, step in enumerate(c.steps["states"]):
                sim = state_similarity(arr[i], c)
                sim["block"] = label["states"]
                states.extend({"case": name, "state": comp, "step": step, **row} for row in sim.to_dict("records"))
        tweedie_steps, x0 = c.tweedie()
        st = settling(x0, c)
        st.insert(0, "step", [tweedie_steps[i] for i in st["index"]])
        settle.extend({"case": name, **row} for row in st.drop(columns="index").to_dict("records"))

    prim = pd.DataFrame(primary).groupby(["case", "step", "block"], as_index=False).first()
    tables = {"primary": prim, "rollout": pd.DataFrame(roll), "paths": pd.DataFrame(paths),
              "localization": pd.DataFrame(local), "states": pd.DataFrame(states), "settling": pd.DataFrame(settle)}
    for t, df in tables.items():
        df.to_csv(out / f"{t}.csv", index=False)

    if {"kept", "lost"} <= clips.keys():
        def grid(case: str, col: str) -> pd.DataFrame:
            d = prim[(prim.case == case) & prim.step.isin(DECISION_STEPS)]
            return d.pivot(index="step", columns="block", values=col).loc[list(DECISION_STEPS)]
        r_kept = grid("kept", "R")
        decision = retrieving_blocks(r_kept.to_numpy(), grid("kept", "P")[r_kept.columns].to_numpy(),
                                     grid("lost", "R")[r_kept.columns].to_numpy(), blocks=r_kept.columns)
        decision.to_csv(out / "decision.csv", index=False)
        summary["retrieving_blocks"] = decision.block[decision.retrieving].tolist()
        summary["retrieving_blocks_strict"] = decision.block[decision.strict].tolist()
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kept", required=True, type=Path, help="clip folder of the case ReCamMaster keeps")
    ap.add_argument("--lost", required=True, type=Path, help="clip folder of the case it loses")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    summary = analyse({"kept": Clip.load(a.kept), "lost": Clip.load(a.lost)}, a.out)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
