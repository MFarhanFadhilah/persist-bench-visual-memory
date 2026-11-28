# E3W — the model turns, we slide (28 Nov 2026)

- **Question.** If ReCamMaster renders only the turn (the rotation-only camera) and we apply the camera's translation
  ourselves, by geometry, does the object land in its place in the requested view?
- **Pre-registration.** `prereg/E3W.md`, committed before any warp was computed.
- **Run.** Analysis of existing clips, no new clips: E3I's `rotonly_full` (vmem da24897, seed 0, 50 steps; white
  building and dam tower), and secondarily `inject10_rotonly_full`. CPU only.
- **Method, in short** (full detail in the prereg):
  - triangulate the object from the input alone (input-view masks, input cameras);
  - slide each frame's tracked object mask from the clip's camera (first position, turned) to the requested camera
    with `vmem.data.reproject.warp`;
  - score IoU against the requested view's object mask, as in E3I.

## 28 Nov: plan

- **Why.** E3I scored the rotation-only clip against the requested footage without the camera's translation, so part
  of each miss is the slide that was never applied: ~48 px for the white building, ~10 px for the tower (E3I 9d).
- **Primary reading:** the white building's IoU in the hidden frames, 0.33 before the slide. Works if >= 0.50 and
  +0.15.
- **No-harm check:** the dam tower, 0.86 before; no harm if >= 0.80.
