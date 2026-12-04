"""hans_e1 Phase 6: `warp_guide.py build` for one case on the Mac's MPS (fp32), unchanged otherwise.

warp_guide.py's own CLI loads Depth Pro with depth_check.load_depth_pro's default device ("cuda"), which the Mac
does not have. This wrapper does exactly what that CLI's `build` does (same depth_fn: Depth Pro's depth rescaled by
fx / f_est, then warp_guide.build), with device="mps", as input_depth_all.py ran when it fitted the draw's s
(registration: guides on the Mac, so the guide's s and the draw's s come from the same precision).

    python experiments/08_scaling_ablations/scripts/p6/build_guide_mps.py --case-dir <data>/static/<uid> --out <data>/ttm/<uid> \\
        --checkpoint ~/e3m_results/p4/tools/ml-depth-pro/checkpoints/depth_pro.pt
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

HANS_E1 = Path(__file__).resolve().parents[1]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, next(p for p in (HANS_E1 / f"{name}.py", HANS_E1.parents[1] / "_shared" / f"{name}.py") if p.exists()))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    from PIL import Image

    wg = _load("warp_guide")
    model = _load("depth_check").load_depth_pro(a.checkpoint, device=a.device)

    def depth_fn(frame, fx):                            # as warp_guide.main's build branch
        depth, f_est = model(Image.fromarray(frame))
        return depth * (fx / f_est)

    t0 = time.time()
    rec = wg.build(a.case_dir, a.out, depth_fn)
    rec["built_on"] = f"{a.device} (build_guide_mps.py), {time.time() - t0:.0f} s"
    (Path(a.out) / "warp.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "scale_fit"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
