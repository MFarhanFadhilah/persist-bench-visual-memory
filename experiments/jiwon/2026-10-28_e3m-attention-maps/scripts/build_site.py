"""The results as one page with in-page tabs, each finding stated before its evidence: 1 the outputs and the attention
maps, 2 which blocks, 3 when and how much, 4 the flow composed block by block, 5 the causal test (E3K), 6 the early
blocks, and an appendix (E3S, methods, limits). Reads the page data written by build_data.py, build_findings.py,
build_explorer.py, key_view.py, flow.py, flow_paths.py, early_blocks.py, e3k.py and verify_pass2.py, and three
figures; writes $E3M_RESULTS/site/index.html.

The map files (site/maps/) and the videos (site/videos/) are served next to the page, not inlined.
"""
import base64
import io
import json
from pathlib import Path

import _paths  # noqa: E402  (puts the repository on sys.path; locations come from the environment)
from PIL import Image

SITE = _paths.SITE
TEMPLATE = Path(__file__).with_name("site_template.html")
# Fields the dropped sections (output stills, the block-18 strips) used; the rest of each file is read by the page.
UNUSED_READOUT = ("maps", "mapMax", "inputObject", "queryObject", "inputFrames", "outputFrames", "queryFrames")
UNUSED_FINDINGS = ("views", "queryMasks", "queryFrame", "objectShareInput")


def jpeg(path: Path, width: int = 1800, quality: int = 80) -> str:
    img = Image.open(path).convert("RGB")
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


readout = json.loads((SITE / "data.json").read_text())
for c in readout["cases"].values():
    for k in UNUSED_READOUT:
        c.pop(k)
for k in ("strip", "queryFrame", "heads"):
    readout.pop(k)
findings = json.loads((SITE / "findings_data.json").read_text())
for c in findings["cases"].values():
    for k in UNUSED_FINDINGS:
        c.pop(k, None)
explorer = json.loads((SITE / "explorer_data.json").read_text())
early = json.loads((_paths.ANALYSIS / "early_blocks.json").read_text())
for c in early["cases"].values():
    c["byStep"]["10"].pop("strip", None)                  # the page draws the raw maps from the map files instead

data = json.dumps({"readout": readout, "findings": findings, "explorer": explorer,
                   "flow": json.loads((_paths.ANALYSIS / "flow.json").read_text()),
                   "e3k": json.loads((_paths.ANALYSIS / "e3k.json").read_text()),
                   "blocks": json.loads((_paths.ANALYSIS / "blocks.json").read_text()),
                   "flowPaths": json.loads((_paths.ANALYSIS / "flow_paths.json").read_text()),
                   "early": early,
                   "keyView": json.loads((_paths.ANALYSIS / "key_view.json").read_text())}, separators=(",", ":"), allow_nan=False)
page = (TEMPLATE.read_text()
        .replace("__DATA__", data.replace("</", "<\\/"))
        .replace("__LOSTFIG__", jpeg(_paths.FIGURES / "lost_tower_frames.png"))
        .replace("__KEPTFIG__", jpeg(_paths.FIGURES / "kept_object_frames.png"))
        .replace("__TRACKFIG__", jpeg(_paths.FIGURES / "tracked_objects.png", width=2391)))
(SITE / "index.html").write_text(page)
print("index.html %.2f MB" % ((SITE / "index.html").stat().st_size / 1e6))
