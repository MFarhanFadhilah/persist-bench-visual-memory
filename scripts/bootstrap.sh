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
#   VMEM_GIT_EMAIL the email of YOUR GitHub account (Settings → Emails, e.g.
#                <id>+<username>@users.noreply.github.com). GitHub shows commits
#                under whichever account owns this email, so never guess it.
set -euo pipefail

: "${VMEM_REPO:?not set. Use: export VMEM_REPO=owner/repo (or set it in the pod Environment Variables)}"
: "${VMEM_PERSON:?not set. Use: export VMEM_PERSON=<your name>}"
: "${VMEM_GIT_EMAIL:?not set. Use: export VMEM_GIT_EMAIL=<id>+<username>@users.noreply.github.com (GitHub → Settings → Emails)}"
BRANCH=${VMEM_BRANCH:-main}
DIR=/root/vmem

if [ -n "${GITHUB_TOKEN:-}" ]; then
  # Credentials live on the pod disk only (wiped when the pod terminates).
  git config --global credential.helper "store --file=/root/.git-credentials"
  printf 'https://x-access-token:%s@github.com\n' "$GITHUB_TOKEN" > /root/.git-credentials
  chmod 600 /root/.git-credentials
fi
git config --global user.name  "$VMEM_PERSON"
git config --global user.email "$VMEM_GIT_EMAIL"

if [ -d "$DIR/.git" ]; then
  git -C "$DIR" pull -q --ff-only
else
  git clone -q -b "$BRANCH" "https://github.com/${VMEM_REPO}.git" "$DIR"
fi
bash "$DIR/scripts/pod_setup.sh"
