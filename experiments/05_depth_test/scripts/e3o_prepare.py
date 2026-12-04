"""E3O (prereg/E3O.md): prepare the three scenes' media and write their case table.

    python e3o_prepare.py --archive ~/e3m_v2/e3o_scenes/persistbench_data --out ~/e3m_media

Media: the team's vmem.data.prepare.prepare_case on each case (PersistBench's layout, the request_46 archive); the
case tables are not touched (two of the three scenes are outside Dev/Test). Table data/cases/e3o_offset.csv: the
REFERENCE view is the input video here (the requested view's footage, which keeps the objects in view, so memory plays
no part), its own camera is both the requested camera and the camera_reference (with no offset the right output is the
input itself), the reference mask stands in for both masks, and there are no hidden frames. Prompts: vwTFM's reviewed
caption_final; the two others drafted from the reference footage with data/cases/caption_instruction.txt (E3O.md).
"""
import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from vmem.data.archive import DatasetCase  # noqa: E402
from vmem.data.prepare import prepare_case  # noqa: E402

SCENES = {  # role: uid (the object's depth triangulated from its reference track, E3O.md)
    "near": "Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001",
    "middle": "Travel_Events_R_rM_y5P9KY_0000001_obj_0025",
    "far": "Film_Animation_vwTFMeeFads_0000017_obj_0003",
}
PROMPTS = {
    "Autos_Vehicles_w4-_aKB8W7s_0000001_obj_0001": (
        "An outdoor holiday display at a theme park on a sunny day. At its centre stands a tall artificial Christmas "
        "tree with dense dark green branches, decorated with large yellow ribbon bows, small red baubles, silver and "
        "white hanging ornaments, and a gold star at the top. Behind the tree rises a tall painted backdrop panel in "
        "bright red and purple with a curling gold pattern along the top, a round purple emblem with white script, and "
        "a yellow band with red lettering. Smaller undecorated pine trees stand on both sides of the decorated tree. To "
        "the left, a low wall painted light blue with large white snowflakes runs behind the trees, and a person in a "
        "red shirt stands in front of it. In the foreground at the lower left, a visitor with dark curly hair and a red "
        "top stands close by. The ground is covered with a red carpet with a gold pattern. Above the display, a metal "
        "lighting truss, leafy trees and the tiled roofs of low beige buildings appear under a clear blue sky."),
    "Travel_Events_R_rM_y5P9KY_0000001_obj_0025": (
        "A sunny city park with large spreading oak trees under a clear, deep blue sky. Several mature trees with thick "
        "dark trunks and wide, dense canopies of small green leaves stand across a dry lawn, their long branches "
        "reaching low and far to the sides. A wide light grey paved path runs along the front of the park, where a "
        "small group of people walk in casual clothes: a person dressed in white, a man in a grey t-shirt with a dark "
        "backpack, and others in shorts and t-shirts further along. Low hedges and shrubs line the far side of the "
        "lawn, and a black lamp post stands among the trees. In the distance, a tall pale high-rise building with rows "
        "of windows rises above the treeline on the left. Sunlight falls through the leaves and casts dappled shadows "
        "on the grass and the path."),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    captions = {r["uid"]: r["caption_final"] for r in csv.DictReader(open(REPO / "data/cases/captions.csv"))}
    rows = []
    for role, uid in SCENES.items():
        feats = prepare_case(DatasetCase.open(a.archive, "static", uid), a.out, vis_root=a.archive)
        d = f"static/{uid}"
        prompt = PROMPTS.get(uid) or captions[uid]
        rows.append({"uid": uid, "subset": "static", "split": f"e3o_{role}", "prompt": prompt,
                     "source_video": f"{d}/reference.mp4", "camera": f"{d}/target_c2w.npy",
                     "source_mask": f"{d}/reference_mask.npz", "reference_mask": f"{d}/reference_mask.npz",
                     "hidden_frames": "", "pool": "e3o", "camera_reference": f"{d}/target_c2w.npy"})
        print(f"{role}: {uid} prepared ({len(prompt.split())}-word prompt; source frames {feats.get('source_frames')})")
    out = REPO / "data/cases/e3o_offset.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
