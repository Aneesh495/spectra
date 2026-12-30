# Standalone persistence curve

Spectra's native Julia topology engine can evaluate zero- and one-dimensional
Betti numbers across multiple scales of a finite point cloud. The utility is
local and uses only Julia's standard library. It does not load a learned
model, external dataset, or accelerator.

Create a headerless numeric CSV, one point per row:

```csv
0,0
1,0
1,1
0,1
```

```sh
julia --startup-file=no tools/persistence_curve.jl square.csv 2 1 0 1
```

```csv
radius,beta0,beta1
2.0,1,0
1.0,1,1
0.0,4,0
1.0,1,1
```

The curve counts connected components and independent cycles at the selected
Rips radii. A square has four isolated vertices at zero, one cycle at radius
one, and no cycle after its diagonal edges and faces enter. Query order and
duplicates are preserved. A bar is active on its half-open interval,
including its birth and excluding its death. The largest query bounds the
filtration; surviving bars are not a claim about larger scales.

The CLI accepts 1–64 points, 1–16 dimensions, a file of at most 64 KiB,
and 1–256 finite nonnegative radii. These CLI resource limits keep dense
triangle enumeration bounded. Invalid input exits nonzero without emitting
a partial CSV. The native Julia API is not limited to these CLI limits.

The native utility suite includes independent exact binary-boundary rank
checks and actual separate-process CLI tests.

## Standalone source capsule

On GNU/Linux, run `bash tools/verify_persistence_curve.sh`. The verifier builds two identical archives, checks the source manifest, executes the native topology and separate-process CLI tests from a relocated extraction, checks an exact CSV receipt and independently repacks the archive. The resulting tar and SHA256 file are in `dist/persistence-curve/`. Julia 1.10+ and standard GNU archive/hash utilities are required; no network or model is used by the capsule.
