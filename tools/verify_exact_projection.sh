#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/relocated"
bash "$root/tools/package_exact_projection.sh" "$stage/one.tar"
bash "$root/tools/package_exact_projection.sh" "$stage/two.tar"
cmp "$stage/one.tar" "$stage/two.tar"
tar -xf "$stage/one.tar" -C "$stage/relocated"
(
  cd "$stage/relocated"
  sha256sum -c SOURCE-MANIFEST.sha256
  for test in test/test_exact_projection_*.jl; do
    julia --startup-file=no "$test"
  done
  printf '%s\n' 'PROJECTION1 3 2 1 0 1 1 1 2 3 1 2 4' > "$stage/input.txt"
  julia --startup-file=no tools/exact_projection_study.jl certify < "$stage/input.txt" > "$stage/proof.txt"
  julia --startup-file=no tools/exact_projection_study.jl verify < "$stage/proof.txt" > "$stage/result.txt"
  grep -Fx 'verified rank=2 sse=1/6' "$stage/result.txt"
  bash tools/package_exact_projection.sh "$stage/repack.tar"
)
cmp "$stage/one.tar" "$stage/repack.tar"
mkdir -p "$root/dist/exact-projection-study"
cp "$stage/one.tar" "$root/dist/exact-projection-study/exact-projection-study.tar"
(
  cd "$root/dist/exact-projection-study"
  sha256sum exact-projection-study.tar > exact-projection-study.tar.sha256
)
echo "EXACT-PROJECTION-RELOCATED verified rank=2 sse=1/6 and identical repack"
