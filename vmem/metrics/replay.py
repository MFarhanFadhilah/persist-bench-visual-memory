"""A PersistBench model that replays a clip we already generated.

``vmem.experiments.run`` is the only thing that drives ReCamMaster; it writes ``video.mp4`` per
clip and knows nothing about PersistBench's directory layout. The official scorer, on the other
hand, wants a predictions directory with ``input/``, ``prediction/`` and the two camera files per
case (``engine._link_existing_results``).

Rather than build that layout by hand, we let PersistBench build it: ``persistbench infer`` with
this model as ``--model`` runs its own staging code and calls :meth:`predict`, which returns the
frames of the finished clip instead of generating anything. No GPU and no weights are involved, and
the resulting directory is byte-for-byte the shape upstream expects.

    persistbench infer --model vmem.metrics.replay:ReplayModel \\
        --model-config <written by vmem.metrics.pipeline> --name E1_ablate_b07 --output <outputs>

The clip is looked up by (experiment, condition, seed) plus the case's subset and uid; the folder's
``meta.json`` is checked, so a stale or mismatched clip is a loud error rather than a wrong score.
``source`` selects which video of the folder is replayed: ``video.mp4`` for the prediction itself,
``tweedie_s10.mp4`` to score a per-step x0 estimate as if it were a prediction
(``docs/ablation_plan.md`` section 5.3).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vmem.experiments.clips import clip_dir, read_video
from vmem.metrics.persistbench import BaseModel, ModelInput, ModelOutput, split_case_uid

DEFAULT_SOURCE = "video.mp4"


class ReplayModel(BaseModel):
    """PersistBench's model interface over clips that are already on disk."""

    def __init__(
        self,
        device: str = "cpu",
        *,
        outputs_root: str,
        experiment: str,
        condition: str,
        seed: int,
        num_frames: int = 81,
        height: int = 480,
        width: int = 832,
        source: str = DEFAULT_SOURCE,
    ):
        super().__init__(device=device)
        self.outputs_root = Path(outputs_root)
        self.experiment = experiment
        self.condition = condition
        self.seed = int(seed)
        self.source = source
        # PersistBench resamples the dataset to these, so `predict` can return the clip unchanged.
        # Instance attributes, not class ones: BaseModel reads them through eval_length/eval_reso,
        # and writing the class would make two models in one process share one geometry.
        self.num_frames = int(num_frames)
        self.resolution = (int(height), int(width))
        self.provenance = {
            "model": "replay of a finished vmem clip (no generation)",
            "experiment": experiment,
            "condition": condition,
            "seed": self.seed,
            "source": source,
            "outputs_root": str(self.outputs_root),
        }

    # -- lookup -----------------------------------------------------------------------------------
    def clip_dir_for(self, case_uid: str) -> Path:
        subset, uid = split_case_uid(case_uid)
        directory = clip_dir(self.outputs_root, self.experiment, self.condition, uid, self.seed)
        if not directory.is_dir():
            raise FileNotFoundError(
                f"{case_uid}: no clip at {directory}. Generate it first "
                f"(vmem.experiments.run with experiment={self.experiment!r}, condition={self.condition!r}, "
                f"seed={self.seed})."
            )
        self._check_meta(directory, subset, uid, case_uid)
        return directory

    @staticmethod
    def _check_meta(directory: Path, subset: str, uid: str, case_uid: str) -> None:
        """The clip folder is named by uid alone, so two cases that share a uid across subsets would
        land in the same folder. ``meta.json`` carries the case, so the mismatch is caught here
        instead of silently scoring the wrong subset."""
        path = directory / "meta.json"
        if not path.is_file():
            return  # an older clip; nothing to check against
        case = (json.loads(path.read_text()) or {}).get("case") or {}
        found = (case.get("subset"), case.get("uid"))
        if found != (None, None) and found != (subset, uid):
            raise ValueError(
                f"{case_uid}: {directory} holds subset={found[0]!r} uid={found[1]!r}. "
                "Two cases share a uid across subsets; re-run that condition with per-subset output "
                "folders before scoring."
            )

    # -- the model --------------------------------------------------------------------------------
    def predict(self, sample: ModelInput) -> ModelOutput:
        path = self.clip_dir_for(sample.uid) / self.source
        if not path.is_file():
            raise FileNotFoundError(f"{sample.uid}: {path} does not exist (is {self.source!r} the right video?)")
        frames = read_video(path, num_frames=len(sample.input_frames))
        expected = sample.input_frames.shape
        if frames.shape != expected:
            raise ValueError(
                f"{sample.uid}: {path} is {frames.shape}, PersistBench staged the case as {expected}. "
                "The sampling block of the generating config and this model's num_frames/height/width "
                "have to agree."
            )
        return ModelOutput(frames)

    def describe(self) -> dict[str, Any]:
        return dict(self.provenance)
