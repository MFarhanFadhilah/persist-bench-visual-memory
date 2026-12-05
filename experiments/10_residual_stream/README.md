# 10 · The residual stream: does the model remember, or only place?

Report §8.2, "Does the model remember, or only place?" · no slide. Three follow-ups on the retained case
(`People_Blogs_4AEMa_Zt4_4_0000007_obj_0000`, seed 0), all by Shifeng:

| Folder | Report claim | Registered? | Runs on this branch? |
|---|---|---|---|
| [`object_direction/`](object_direction/) | the input object is a direction occupying 5–140 of the 1,536 channels, reaching 0.48 of the input's own object-versus-background contrast at block 17 | exploratory | yes (`vmem.analysis.object_direction`) |
| [`head_circuits/`](head_circuits/) | the strongest readers of the input object are heads in block 18 (heads 5, 8 and 11), and their writes point against this direction | exploratory | yes (numpy scripts on E3M's logged states) |
| [`e3u_direction_removal/`](e3u_direction_removal/) | removing the direction from the hidden frames at blocks 12–23 erased the whole scene, as did a control along the direction of the object's surroundings, while a random direction left the clip intact | pre-registered (E3U) | no: at `492d68f` plus two patches ([steps](e3u_direction_removal/README.md#reproduce)) |

Review: Shifeng, 4 Dec 2026 (T55). The index's claims check against each folder's result files.

All three read E3M's kept-case clip from [02](../02_attention_tracking/) (`configs/e3_maps.yaml`, logged states on).
