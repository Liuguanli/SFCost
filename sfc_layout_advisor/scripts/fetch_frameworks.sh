#!/usr/bin/env bash
# Fetch pinned lakehouse-engine sources into <repo>/frameworks (git-ignored).
# The sources are only read when checking engine behaviour; the advisor never
# links against them.
#
# Usage: sfc_layout_advisor/scripts/fetch_frameworks.sh [hudi] [iceberg] [delta4] [delta]
#        (no argument fetches hudi, iceberg and delta4, the releases of the default
#        Spark 4.1 build; delta is Delta 3.3.3 for the spark35 profile)
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
dest="${FRAMEWORKS_DIR:-$repo_root/frameworks}"

spec() {
  case "$1" in
    hudi)    echo "https://github.com/apache/hudi.git release-1.2.1" ;;
    iceberg) echo "https://github.com/apache/iceberg.git apache-iceberg-1.12.0" ;;
    delta)   echo "https://github.com/delta-io/delta.git v3.3.3" ;;
    delta4)  echo "https://github.com/delta-io/delta.git v4.4.1" ;;
    *) return 1 ;;
  esac
}

names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  names=(hudi iceberg delta4)
fi

mkdir -p "$dest"
for name in "${names[@]}"; do
  if ! s="$(spec "$name")"; then
    echo "unknown framework: $name" >&2
    exit 2
  fi
  url="${s% *}"
  tag="${s#* }"
  target="$dest/$name"
  if [ -d "$target/.git" ]; then
    have="$(git -C "$target" describe --tags --exact-match 2>/dev/null || true)"
    if [ "$have" = "$tag" ]; then
      echo "$name: $tag already present"
    else
      echo "$name: $target exists at '${have:-unknown}', expected $tag; leaving it unchanged" >&2
    fi
    continue
  fi
  echo "$name: cloning $tag"
  git clone --quiet --depth 1 --single-branch --branch "$tag" "$url" "$target"
done
