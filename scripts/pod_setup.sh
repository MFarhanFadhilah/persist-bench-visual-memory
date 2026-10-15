#!/usr/bin/env bash
# Set up a fresh RunPod pod (~3 min). Called by /workspace/setup.sh
# (= scripts/bootstrap.sh) after it has cloned this repo to /root/vmem.
#
# Rules this follows (global volume at /workspace):
#   * code + Python packages on the pod disk (/root), never on the volume
#     (no chmod there, so git clones and venvs break);
#   * weights, data, outputs, logs on the volume;
#   * each pod writes its own env record files (no shared appends).
set -euo pipefail

RCM_DIR=/root/ReCamMaster
RCM_URL=https://github.com/KwaiVGI/ReCamMaster.git
RCM_COMMIT=fcf98bc86e876bb534518cd99e8a65b282f0f16e
VMEM_DIR=/root/vmem
VOL=/workspace
STAGE=/root/stage
# The image points pip's cache at the volume, which pip can't use (no chmod).
export PIP_CACHE_DIR=/root/.cache/pip

[ -d "$VOL" ] || { echo "ERROR: $VOL not mounted (global volumes attach to GPU pods only)"; exit 1; }

echo "== ReCamMaster @ ${RCM_COMMIT:0:7}"
if [ ! -d "$RCM_DIR/.git" ]; then
  git clone -q "$RCM_URL" "$RCM_DIR"
fi
git -C "$RCM_DIR" fetch -q origin || true
git -C "$RCM_DIR" checkout -q "$RCM_COMMIT"

echo "== Python packages (pod disk)"
pip install -q "setuptools<81"
pip install -q --no-build-isolation -e "$RCM_DIR"
pip install -q pandas pyyaml
pip install -q --no-build-isolation --no-deps -e "$VMEM_DIR"

echo "== Link weights from the volume"
# The repo ships a placeholder models/ folder; replace it with a link so the
# original inference_recammaster.py also works from $RCM_DIR.
if [ ! -L "$RCM_DIR/models" ]; then rm -rf "$RCM_DIR/models"; fi
ln -sfn "$VOL/models" "$RCM_DIR/models"

mkdir -p "$STAGE" "$VOL/env" "$VOL/logs/manifest" "$VOL/logs/spend" "$VOL/logs/sessions" "$VOL/outputs"

echo "== Environment record"
STAMP=$(date -u +%Y%m%d-%H%M%S)
POD=${RUNPOD_POD_ID:-$(hostname)}
TMP=$STAGE/_env; mkdir -p "$TMP"
pip freeze > "$TMP/pip_freeze.txt"
{
  echo "date_utc: $STAMP"
  echo "pod_id: $POD"
  echo "person: ${VMEM_PERSON:-unset}"
  echo "gpu: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo none)"
  echo "python: $(python --version 2>&1)"
  python - <<'EOF'
import torch, transformers
print(f"torch: {torch.__version__} (cuda {torch.version.cuda})")
print(f"transformers: {transformers.__version__}")
for m in ("flash_attn_interface", "flash_attn", "sageattention"):
    try:
        __import__(m); print(f"attention_backend_available: {m}")
    except Exception:
        pass
EOF
  echo "recammaster_commit: $(git -C "$RCM_DIR" rev-parse HEAD)"
  echo "vmem_commit: $(git -C "$VMEM_DIR" rev-parse HEAD)"
} > "$TMP/env.txt"
# One new file per pod; plain cp (no -p: the volume rejects chmod).
cp "$TMP/pip_freeze.txt" "$VOL/env/pip_freeze_${STAMP}_${POD}.txt"
cp "$TMP/env.txt"        "$VOL/env/pod_${STAMP}_${POD}.txt"
git -C "$RCM_DIR" rev-parse HEAD > "$TMP/rcm.txt" && cp "$TMP/rcm.txt" "$VOL/env/recammaster_commit.txt"
cat "$TMP/env.txt"

echo
echo "Ready. Next:"
echo "  cd $VMEM_DIR && python -m vmem.experiments.run --config configs/smoke.yaml --dry-run"
echo "When done: bash $VMEM_DIR/scripts/end_session.sh   (logs spend, pushes logs, reminds you to stop the pod)"
