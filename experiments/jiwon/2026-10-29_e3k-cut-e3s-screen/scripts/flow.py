"""Attention rollout read against token shares: where the hidden frames' object region's flow through all 30 blocks
ends up, as a multiple of what an even spread over tokens would give each destination. Reads analysis/rollout.csv
(``python -m vmem.analysis.e3m``); writes analysis/flow.json."""
import json

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
import pandas as pd

from vmem.analysis.e3m import BACKGROUND, NEAR, OBJECT, Clip  # noqa: E402

CASES = {"kept": "People_Blogs_4AEMa_Zt4_4_0000007_obj_0000", "lost": "Film_Animation_vwTFMeeFads_0000017_obj_0003"}
SETS = ["input_object", "input_near", "input_background", "generated_visible_object", "generated_hidden_object", "generated_other"]

roll = pd.read_csv(_paths.ANALYSIS / "rollout.csv")
out = {"sets": SETS, "cases": {}}
for name, uid in CASES.items():
    c = Clip.load(str(_paths.OUT / f"{uid}_s0"))
    every = range(c.frames)
    groups = {"input_object": c.groups(1, every, OBJECT), "input_near": c.groups(1, every, NEAR),
              "input_background": c.groups(1, every, BACKGROUND),
              "generated_visible_object": c.groups(0, c.generated_visible, OBJECT),
              "generated_hidden_object": c.groups(0, c.hidden, OBJECT)}
    share = {k: c.share(v) for k, v in groups.items()}
    share["generated_other"] = 1.0 - sum(share.values())
    rows = roll[(roll.case == name) & (roll.weights == "attention")].sort_values("step")
    out["cases"][name] = {"steps": rows.step.tolist(), "tokenShare": share,
                          "share": {k: rows[k].tolist() for k in SETS},
                          "enrichment": {k: (rows[k] / share[k]).tolist() for k in SETS}}
    s10 = rows[rows.step == 10].iloc[0]
    print(name, " ".join(f"{k} {s10[k]:.3f} ({s10[k] / share[k]:.2f}x)" for k in SETS))
(_paths.ANALYSIS / "flow.json").write_text(json.dumps(out, separators=(",", ":")))
