#!/usr/bin/env bash
# Build the JOSS draft PDF locally, mirroring .github/workflows/draft-pdf.yml.
# Usage: paper/build.sh [extra inara flags, e.g. -p to drop the draft watermark]
# Output: paper/paper.pdf
set -euo pipefail

# Mount the repo root: paper.md references figures in ../docs/src/images.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cmd=(docker run --rm
  --volume "$repo_root":/data
  --user "$(id -u):$(id -g)"
  --env JOURNAL=joss
  openjournals/inara
  -o pdf "$@" paper/paper.md)

# If the shell predates being added to the docker group, the socket is not
# accessible yet; run docker under the docker group via sg instead.
if docker info >/dev/null 2>&1; then
  "${cmd[@]}"
elif id -nG "$USER" | grep -qw docker || getent group docker | grep -qw "$USER"; then
  sg docker -c "$(printf '%q ' "${cmd[@]}")"
else
  echo "error: cannot reach the docker daemon; add yourself to the docker group" >&2
  exit 1
fi

echo "Wrote $repo_root/paper/paper.pdf"
