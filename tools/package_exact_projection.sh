#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
root="$(cd "$(dirname "$0")/.." && pwd)"
[[ $# -eq 1 ]] || { echo "usage: bash tools/package_exact_projection.sh OUTPUT.tar" >&2; exit 1; }
out="$(realpath -m "$1")"
[[ ! -e "$out" ]] || { echo "output already exists" >&2; exit 1; }
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
files=(
  LICENSE
  docs/exact-projection-study.md
  src/math/exact_projection_study.jl
  src/math/exact_projection_diagnostics.jl
  src/math/exact_projection_verify.jl
  src/math/exact_projection_codec.jl
  test/test_exact_projection_study.jl
  test/test_exact_projection_diagnostics.jl
  test/test_exact_projection_verify.jl
  test/test_exact_projection_codec.jl
  tools/exact_projection_study.jl
  tools/package_exact_projection.sh
  tools/verify_exact_projection.sh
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
printf '%s\n' "EXACT-PROJECTION-PACKAGE $(stat -c %s "$out") bytes $(sha256sum "$out" | cut -d' ' -f1)"
