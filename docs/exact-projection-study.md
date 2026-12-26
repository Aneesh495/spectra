# Exact finite feature projection study

An independent Julia baseline for synthetic, finite feature fitting over
the rationals. Unlike floating-point approximation, the projection, residual
and squared error here are exact. Orthogonal basis columns are not normalized
with square roots; each is a rational linear combination of input columns.
A rank-deficient design still has a unique fitted vector; its coefficient
representative is not claimed unique. Explicit dimension, rational bit and
work limits return no partial solution.

This is a mathematical baseline for finite feature approximation, not a
claim of real neural operator performance or physical modelling. The native
Julia1.10.12 utility workflow exercises the standalone test without loading
the existing numerical engine.

## Detached proof and exact feature diagnostics

Multi-output projection shares one orthogonal basis; exact deletion of a
feature measures residual error increase in the finite synthetic design, not
real-world feature relevance. The independent verifier checks both span
inclusions, orthogonal residuals and the exact Pythagorean error identity.
Use this row-major input with two feature columns and three observations:

```text
PROJECTION1
3 2
1 0
1 1
1 2
3
1 2 4
```

```sh
julia --startup-file=no tools/exact_projection_study.jl certify < input.txt > proof.txt
julia --startup-file=no tools/exact_projection_study.jl verify < proof.txt
```

The verifier reports `verified rank=2 sse=1/6`. The hard independent test
uses 32 orthogonal signed label patterns, 16 features of rank 8 and a known
orthogonal residual with exact squared error 416. No real dataset is used.

## Reproducible Linux source package

`bash tools/package_exact_projection.sh projection-study.tar` creates a
source-only archive with the exact finite mathematics, CLI, native tests,
and SHA-256 manifest. It contains no trained model, real dataset or physical
simulation. Extract into an empty directory and use Julia 1.10 or later;
no external Julia packages are required. The pinned native workflow runs
all four suites from the relocated archive, checks a real CLI round trip,
and reproduces the archive byte-for-byte. Invoke
`bash tools/verify_exact_projection.sh` to execute the same source gate.
