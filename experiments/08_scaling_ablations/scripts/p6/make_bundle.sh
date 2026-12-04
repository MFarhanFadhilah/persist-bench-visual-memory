#!/usr/bin/env bash
# hans_e1 Phase 6, checklist step 7: the two tars for p6_colab.ipynb, for the 20 cases in use (p6_slots.csv).
#   hans_p6.tar          data/static/<uid>/, data/ttm/<uid>/ (Mac-built guides), data/p6_scaled/<uid>/
#   hans_p6_dataset.tar  pb_p6_dataset/: the scoring dataset reduced to the 20 cases (case folders copied unchanged
#                        from ~/pb_p6_dataset, data.db = the release index with only these rows; vmem's
#                        scoring_dataset.write_index + check, as p6_smoke_dataset.py)
# Refuses unless every one of the 20 guides passes replacement rule (b) (p6_prepare.rule_b) and the tables pass
# p6_prepare.py check. CPU only. Then copy both tars to MyDrive/vmem_e3m/.
#
#   bash experiments/08_scaling_ablations/scripts/p6/make_bundle.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
PY="${PY:-$REPO/.venv/bin/python}"
SRC="${SRC:-$HOME/hans_e1_runpod/p6}"              # holds data/{static,ttm,p6_scaled}/<uid>/
DATASET_SRC="${DATASET_SRC:-$HOME/pb_p6_dataset}"  # the 26-case scoring dataset (p6_media.py)
WORK="${WORK:-$HOME/hans_p6_bundle}"               # pb_p6_dataset/ (20 cases) is built here
OUT="${OUT:-$HOME}"

cd "$REPO"
"$PY" "$HERE/p6_prepare.py" check --data-root "$SRC/data"
uids=$("$PY" - "$HERE" "$SRC/data/ttm" <<'EOF'
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("p6_prepare", Path(sys.argv[1]) / "p6_prepare.py")
pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)
st = pp.read_slots()
bad = pp.rule_b(Path(sys.argv[2]), st)
if bad:
    sys.exit("REFUSING: not every guide passes rule (b):\n  " + "\n  ".join(bad))
print("\n".join(pp.in_use(st)["uid"]))
EOF
)
n=$(echo "$uids" | wc -l | tr -d ' ')
[[ "$n" == 20 ]] || { echo "expected 20 cases in use, got $n"; exit 1; }
echo "rule (b): all 20 guides pass"

paths=()
for u in $uids; do
  for d in static ttm p6_scaled; do
    [[ -d "$SRC/data/$d/$u" ]] || { echo "missing $SRC/data/$d/$u"; exit 1; }
    paths+=("data/$d/$u")
  done
done
COPYFILE_DISABLE=1 tar -cf "$OUT/hans_p6.tar" -C "$SRC" "${paths[@]}"
echo "wrote $OUT/hans_p6.tar ($(du -h "$OUT/hans_p6.tar" | cut -f1), ${#paths[@]} folders)"

mkdir -p "$WORK"
rm -rf "$WORK/pb_p6_dataset"
"$PY" - "$HERE" "$DATASET_SRC" "$WORK/pb_p6_dataset" "$REPO" <<'EOF'
import importlib.util, sys
from pathlib import Path
import pandas as pd
here, src, out, repo = map(Path, sys.argv[1:5])
sys.path.insert(0, str(repo))
spec = importlib.util.spec_from_file_location("p6_prepare", here / "p6_prepare.py")
pp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pp)
spec = importlib.util.spec_from_file_location("p6_smoke_dataset", here / "p6_smoke_dataset.py")
sd = importlib.util.module_from_spec(spec); spec.loader.exec_module(sd)
from vmem.data.scoring_dataset import check
cs = pd.DataFrame({"subset": pp.SUBSET, "uid": pp.in_use(pp.read_slots())["uid"]})
n = sd.build(src, out, cs)                         # copies finished case folders, write_index from src's data.db
problems = check(out)
for p in problems:
    print("  PROBLEM:", p)
if problems or n != 20:
    sys.exit(f"scoring dataset: {n} rows, {len(problems)} problems")
print(f"scoring dataset: data.db {n} rows, check() 0 problems")
EOF
COPYFILE_DISABLE=1 tar -cf "$OUT/hans_p6_dataset.tar" -C "$WORK" pb_p6_dataset
echo "wrote $OUT/hans_p6_dataset.tar ($(du -h "$OUT/hans_p6_dataset.tar" | cut -f1))"
echo "next: copy $OUT/hans_p6.tar and $OUT/hans_p6_dataset.tar to MyDrive/vmem_e3m/"
