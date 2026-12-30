#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/relocated"
bash "$root/tools/package_persistence_curve.sh" "$stage/one.tar"
bash "$root/tools/package_persistence_curve.sh" "$stage/two.tar"
cmp "$stage/one.tar" "$stage/two.tar"
tar -xf "$stage/one.tar" -C "$stage/relocated"
(
  cd "$stage/relocated"
  sha256sum -c SOURCE-MANIFEST.sha256
  julia --startup-file=no test/test_persistence_topology.jl
  julia --startup-file=no test/test_persistence_curve_cli.jl
  printf '0,0\n1,0\n1,1\n0,1\n' > "$stage/square.csv"
  julia --startup-file=no tools/persistence_curve.jl "$stage/square.csv" 2 1 0 1 > "$stage/actual.csv"
  printf 'radius,beta0,beta1\n2.0,1,0\n1.0,1,1\n0.0,4,0\n1.0,1,1\n' > "$stage/expected.csv"
  cmp "$stage/expected.csv" "$stage/actual.csv"
  bash tools/package_persistence_curve.sh "$stage/repack.tar"
)
cmp "$stage/one.tar" "$stage/repack.tar"
mkdir -p "$root/dist/persistence-curve"
cp "$stage/one.tar" "$root/dist/persistence-curve/persistence-curve.tar"
(
  cd "$root/dist/persistence-curve"
  sha256sum persistence-curve.tar > persistence-curve.tar.sha256
)
echo "PERSISTENCE-CURVE-RELOCATED exact native square receipt, suite and identical repack"
