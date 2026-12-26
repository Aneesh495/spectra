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
