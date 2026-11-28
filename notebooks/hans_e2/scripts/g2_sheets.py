"""E2-G2 (PREREG.md), step 3: blind contact sheets and label templates. No score, bucket or feature is read.

For the items of g2_manifest.csv that are ok, in an order shuffled with numpy default_rng(5787):
  - anonymous ids G2-001, G2-002, ... (the key, g2_key.csv, goes to the work folder, NOT the share folder);
  - one sheet per item, share/sheets/<anon_id>.png: rows input | reference | generated at the same model frames
    (up to 4 visible frames including frame 0, up to 6 hidden ones); hidden frames (PersistBench: input label < 0.3)
    are outlined in red; the object's frame-0 mask is outlined on the INPUT only. No file name, uid or model name.
    With --mp4, also share/sheets/<anon_id>.mp4: the three views side by side over the 81 model frames, red border
    in hidden frames;
  - labellers: each item gets a primary labeller in turn (hans, shifeng, jiwon over the shuffled order); a seeded
    ceil(20% x n) subset gets a second labeller (the next in turn). share/g2_assignment.csv lists who labels what;
    share/g2_label_template_<labeller>.csv is each labeller's sheet to fill (category, confidence, note);
  - share/INSTRUCTIONS.md: the label scheme as registered.

    python notebooks/hans_e2/scripts/g2_sheets.py [--mp4]    # reads $E3M_RESULTS/hans_e2/g2/g2_manifest.csv
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g2_common as g2  # noqa: E402

TILE_W = 208
N_VISIBLE_COLS, N_HIDDEN_COLS = 4, 6
RED, GREY, GREEN, WHITE = (220, 30, 30), (90, 90, 90), (40, 220, 60), (255, 255, 255)
ROWS = (("input", "input_video"), ("reference", "reference_video"), ("generated", "generated_video"))

INSTRUCTIONS = """# E2-G2 labelling instructions (registered in notebooks/hans_e2/PREREG.md)

Each sheet shows the INPUT video (top, with the object outlined in green at frame 0), the REFERENCE view (middle:
what the requested camera should see) and the GENERATED clip (bottom), at the same frames. Frames outlined in RED
are the hidden frames: the object is out of the input view there, so the model has to remember it.

Answer in this order; the first that applies is the label (write it in `category`):
1. `camera_failure`: in the visible frames before the red ones, the generated view does not follow the reference
   (it pans, zooms or drifts so the layout clearly differs), or the scene breaks down (fog, noise, smear); or the
   object leaves the generated view before the red frames while the reference still shows it.
2. `disappeared`: the camera follows, and in most red frames where the reference shows the object, the generated
   frame has no such object, or a clearly different object.
3. `misplaced`: the same object is there in most red frames but clearly away from its reference position (by more
   than about its own width).
4. `correct`: the same object is there, near its reference position, in most red frames.

`confidence`: 1 (unsure) to 3 (sure). `note`: anything odd (optional). Use the .mp4 if the sheet is not enough.
Do not look up the case, its scores or its camera numbers. Fill every row of your own template, then send it back.
"""


def order_and_assign(item_ids: list[str], seed: int = g2.SEED) -> pd.DataFrame:
    """Shuffled order -> anonymous ids, primary labeller in turn, a seeded 20% with a second labeller."""
    rng = np.random.default_rng(seed)
    ids = sorted(item_ids)
    shuffled = [ids[i] for i in rng.permutation(len(ids))]
    n = len(shuffled)
    k = math.ceil(g2.DOUBLE_SHARE * n)
    double = set(rng.permutation(n)[:k].tolist())
    L = g2.LABELLERS
    rows = [{"anon_id": f"G2-{i + 1:03d}", "item_id": it, "primary": L[i % len(L)],
             "second": L[(i + 1) % len(L)] if i in double else ""} for i, it in enumerate(shuffled)]
    return pd.DataFrame(rows)


def pick_columns(hidden: np.ndarray, n: int = g2.N_MODEL) -> tuple[list[int], set[int]]:
    hidden = np.asarray(sorted(set(int(h) for h in hidden)))
    first_h = int(hidden[0]) if len(hidden) else n
    vis = np.unique(np.round(np.linspace(0, max(first_h - 1, 0), N_VISIBLE_COLS)).astype(int)) if first_h > 0 else []
    hid = (hidden[np.unique(np.round(np.linspace(0, len(hidden) - 1, N_HIDDEN_COLS)).astype(int))]
           if len(hidden) else [])
    return sorted(set(map(int, vis)) | set(map(int, hid))), set(map(int, hidden))


def _tile(frame: np.ndarray, hidden: bool, label: str, outline: np.ndarray | None = None) -> Image.Image:
    img = Image.fromarray(frame).convert("RGB")
    w, h = img.size
    th = round(TILE_W * h / w)
    img = img.resize((TILE_W, th))
    if outline is not None and outline.any():
        m = Image.fromarray((outline * 255).astype(np.uint8)).resize((TILE_W, th), Image.NEAREST)
        m = np.asarray(m) > 0
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        arr = np.asarray(img).copy()
        arr[edge] = GREEN
        img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    b = 4 if hidden else 1
    d.rectangle([0, 0, TILE_W - 1, th - 1], outline=RED if hidden else GREY, width=b)
    d.rectangle([b, b, b + 54, b + 12], fill=(0, 0, 0))
    d.text((b + 2, b), label, fill=WHITE)
    return img


def model_frames(frames: np.ndarray) -> np.ndarray:
    return frames if len(frames) == g2.N_MODEL else frames[g2.model_indices(len(frames))]


def load_views(item: g2.Item) -> dict[str, np.ndarray]:
    return {name: model_frames(g2.read_video(item.files[role])[0]) for name, role in ROWS}


def sheet(anon_id: str, views: dict[str, np.ndarray], hidden: np.ndarray, mask0: np.ndarray | None) -> Image.Image:
    cols, hid = pick_columns(hidden)
    rows = []
    for name, _ in ROWS:
        tiles = [_tile(views[name][k], k in hid, f"{name[:3]} f{k}", mask0 if (name == "input" and k == 0) else None)
                 for k in cols]
        row = Image.new("RGB", (TILE_W * len(tiles), tiles[0].size[1]), WHITE)
        for j, t in enumerate(tiles):
            row.paste(t, (j * TILE_W, 0))
        rows.append(row)
    head = 22
    out = Image.new("RGB", (max(r.size[0] for r in rows), head + sum(r.size[1] + 4 for r in rows)), WHITE)
    d = ImageDraw.Draw(out)
    span = f"{int(min(hid))}-{int(max(hid))}" if hid else "none"
    d.text((6, 5), f"{anon_id}   rows: input | reference | generated   red = hidden frames (model frames {span})",
           fill=(0, 0, 0))
    y = head
    for r in rows:
        out.paste(r, (0, y))
        y += r.size[1] + 4
    return out


def side_by_side(path: Path, views: dict[str, np.ndarray], hidden: set[int], fps: float = 10.0) -> None:
    import imageio.v2 as imageio
    with imageio.get_writer(str(path), fps=fps, macro_block_size=8) as w:
        for k in range(g2.N_MODEL):
            tiles = [_tile(views[name][k], k in hidden, f"{name[:3]} f{k}") for name, _ in ROWS]
            h = max(t.size[1] for t in tiles)
            canvas = Image.new("RGB", (TILE_W * 3, h + (-h) % 8), WHITE)
            for j, t in enumerate(tiles):
                canvas.paste(t, (j * TILE_W, 0))
            w.append_data(np.asarray(canvas))


def templates(assign: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for lab in g2.LABELLERS:
        prim = assign[assign.primary == lab].assign(role="primary")
        sec = assign[assign.second == lab].assign(role="second")
        t = pd.concat([prim, sec]).sort_values("anon_id")
        out[lab] = pd.DataFrame({"anon_id": t.anon_id, "labeller": lab, "role": t.role, "category": "",
                                 "confidence": "", "note": ""})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=None, help="default: $E3M_RESULTS/hans_e2/g2/g2_manifest.csv")
    ap.add_argument("--visibility", type=Path, default=g2.default_vis_root())
    ap.add_argument("--share", type=Path, default=None, help="folder to give the labellers (default <work>/share)")
    ap.add_argument("--mp4", action="store_true", help="also write side-by-side mp4s")
    a = ap.parse_args(argv)
    man_path = a.manifest or g2.work_dir() / "g2_manifest.csv"
    man = pd.read_csv(man_path, keep_default_na=False)
    man = man[man.ok.astype(str).str.lower() == "true"]
    share = a.share or man_path.parent / "share"
    if share.resolve() == man_path.parent.resolve():
        raise SystemExit("the share folder must not be the work folder (the key lives there)")
    assign = order_and_assign(list(man.item_id))
    key = assign.merge(man[["item_id", "uid", "model", "case_dir"]], on="item_id")
    key.to_csv(man_path.parent / "g2_key.csv", index=False)
    (share / "sheets").mkdir(parents=True, exist_ok=True)
    by_id = {}
    for d in sorted(set(man.case_dir)):
        for it in g2.items_in(Path(d))[0]:
            by_id[it.item_id] = it
    for _, r in assign.iterrows():
        it = by_id[r.item_id]
        vis, _ = g2.visibility_for(it, a.visibility)
        hidden = g2.hidden_model_frames(vis)
        views = load_views(it)
        mask0 = g2.load_masks(it.files["input_masks"])[0] if "input_masks" in it.files else None
        sheet(r.anon_id, views, hidden, mask0).save(share / "sheets" / f"{r.anon_id}.png")
        if a.mp4:
            side_by_side(share / "sheets" / f"{r.anon_id}.mp4", views, set(map(int, hidden)))
    assign[["anon_id", "primary", "second"]].to_csv(share / "g2_assignment.csv", index=False)
    for lab, t in templates(assign).items():
        t.to_csv(share / f"g2_label_template_{lab}.csv", index=False)
    (share / "INSTRUCTIONS.md").write_text(INSTRUCTIONS)
    n2 = int((assign.second != "").sum())
    print(f"{len(assign)} items, {n2} double-labelled; sheets in {share / 'sheets'}; key in "
          f"{man_path.parent / 'g2_key.csv'} (do not share)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
