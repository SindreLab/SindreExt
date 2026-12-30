#!/usr/bin/env bash
# Only read completed groups from this exact workflow run. Failed-job retries
# keep their run ID but increment GITHUB_RUN_ATTEMPT. Never mix different runs.
set -euo pipefail
[[ "$GITHUB_RUN_ID" =~ ^[1-9][0-9]*$ && "$GITHUB_RUN_ATTEMPT" =~ ^[1-9][0-9]*$ ]]
root="$SINDRE_PROJECT/wheels/runner"
mkdir stages
for group in core point-cloud graph render sparse geometry acceleration attention; do
  for ((attempt=GITHUB_RUN_ATTEMPT; attempt>=1; attempt--)); do
    dir="$root/$GITHUB_RUN_ID-$attempt/stage-$group"
    [[ -f "$dir/stage.sha256" ]] || continue
    # build.py also checks HEAD, Python, Torch/CUDA, arch, component set and
    # the SHA256 of every wheel before packing the final candidate.
    (cd "$dir/stage" && sha256sum --check ../stage.sha256)
    cp -a "$dir/stage" "stages/$group"
    echo "Collected $group from run $GITHUB_RUN_ID attempt $attempt"
    break
  done
  if [[ ! -s "stages/$group/manifest.json" ]]; then
    echo "::error::Missing verified stage $group from this run. Use artifact transfer for runners without shared wheel storage."
    exit 1
  fi
done
