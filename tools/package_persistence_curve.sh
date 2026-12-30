#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
root="$(cd "$(dirname "$0")/.." && pwd)"
[[ $# -eq 1 ]] || { echo "usage: bash tools/package_persistence_curve.sh OUTPUT.tar" >&2; exit 1; }
out="$(realpath -m "$1")"
[[ ! -e "$out" ]] || { echo "output already exists" >&2; exit 1; }
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
files=(
  LICENSE
  docs/persistence-curve.md
  src/sheaves/persistent_homology.jl
  test/test_persistence_topology.jl
  test/test_persistence_curve_cli.jl
  tools/persistence_curve.jl
  tools/package_persistence_curve.sh
  tools/verify_persistence_curve.sh
)
for f in "${files[@]}"; do
  install -D -m 0644 "$root/$f" "$stage/$f"
done
(
  cd "$stage"
  find . -type f ! -name SOURCE-MANIFEST.sha256 -printf '%P\n' | sort | while IFS= read -r f; do sha256sum "$f"; done > SOURCE-MANIFEST.sha256
  chmod 0644 SOURCE-MANIFEST.sha256
  mapfile -t entries < <(find . -type f -printf '%P\n' | sort)
  tar --format=ustar --mtime=@0 --owner=0 --group=0 --numeric-owner --no-recursion -cf "$out" "${entries[@]}"
)
printf '%s\n' "PERSISTENCE-CURVE-PACKAGE $(stat -c %s "$out") bytes $(sha256sum "$out" | cut -d' ' -f1)"
