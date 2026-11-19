# E3O - offset cameras: does ReCamMaster estimate scene depth, and where?

- **Owner:** Jiwon · **Started:** 2026-11-19 · **Status:** registered, ready to launch
- **Question:** shift the requested camera by known amounts in three scenes of very different depth (near ~5, middle
  ~25, far ~250 pose units); does ReCamMaster move near points more than far ones (relative depth), does each scene get
  its own scale (absolute depth), and in which blocks is depth represented and used?
- **Pre-registration:** `prereg/E3O.md`. **Config:** `configs/e3o_offset.yaml` (18 step-10 previews, ~3 h, ~$2.5).
- **Data:** `data/cases/e3o_offset.csv`; media made with `scripts/e3o_prepare.py` (team `prepare_case`) from the
  request_46 archive; the input video is each case's reference footage.
- **Depth:** plane-sweep stereo with the known cameras (`scripts/e3o_measure.py`), checked against SfM.
- **Results:** pending.
