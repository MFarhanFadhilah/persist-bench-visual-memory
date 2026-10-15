#!/usr/bin/env bash
# Copy this file to /workspace/setup.sh once:
#     cp /root/vmem/scripts/bootstrap.sh /workspace/setup.sh
# Then on every new pod:
#     bash /workspace/setup.sh
#
# Needs (set as RunPod pod env vars / secrets, not in any file on the volume):
#   VMEM_REPO   owner/repo on GitHub, e.g. alice/visual-memory-recammaster
#   GITHUB_TOKEN fine-grained token with Contents read/write on that repo
#                (only needed if the repo is private or you want to push)
#   VMEM_PERSON your name, for the manifest and spend log
set -euo pipefail

: "${VMEM_REPO:?not set. Use: export VMEM_REPO=owner/repo (or set it in the pod Environment Variables)}"
: "${VMEM_PERSON:?not set. Use: export VMEM_PERSON=<your name>}"
BRANCH=${VMEM_BRANCH:-main}
DIR=/root/vmem

if [ -n "${GITHUB_TOKEN:-}" ]; then
  # Credentials live on the pod disk only (wiped when the pod terminates).
  git config --global credential.helper "store --file=/root/.git-credentials"
  printf 'https://x-access-token:%s@github.com\n' "$GITHUB_TOKEN" > /root/.git-credentials
  chmod 600 /root/.git-credentials
fi
git config --global user.name  "${VMEM_PERSON:-vmem-pod}"
git config --global user.email "${VMEM_GIT_EMAIL:-${VMEM_PERSON:-vmem-pod}@users.noreply.github.com}"

if [ -d "$DIR/.git" ]; then
  git -C "$DIR" pull -q --ff-only
else
  git clone -q -b "$BRANCH" "https://github.com/${VMEM_REPO}.git" "$DIR"
fi
bash "$DIR/scripts/pod_setup.sh"
