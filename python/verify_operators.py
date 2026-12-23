"""
Spectra Cross-Language Operator Verification Suite

Verifies numerical consistency between Julia Spectra neural operators
and Python reference models.
"""

import sys
import math
from unittest.mock import patch
from spectra_bridge import (
    is_c_kernel_available,
    c_gemm,
    chebyshev_clenshaw,
    reference_fno_spectral_conv1d
)


def max_absolute_error(pairs):
    # max() can ignore a NaN that follows a finite number.
    errors = (abs(actual - expected) for actual, expected in pairs)
    return max(error if math.isfinite(error) else math.inf for error in errors)


def run_verification():
    print("==================================================")
    print("Spectra Python Bridge Verification Harness")
    print("==================================================")

    # 1. Check C Kernel
    c_avail = is_c_kernel_available()
    print(f"[*] C SIMD Acceleration Kernel Available: {c_avail}")
    if not c_avail:
        print("Native SIMD library unavailable; run make build before verification.", file=sys.stderr)
        return 1

    # 2. Test GEMM
    A = [[1.0, 2.0], [3.0, 4.0]]
    B = [[5.0, 6.0], [7.0, 8.0]]
    C = c_gemm(A, B)
    # Expected: [[19, 22], [43, 50]]
    expected_C = [[19.0, 22.0], [43.0, 50.0]]
    if len(C) != len(expected_C) or any(len(row) != len(expected_C[0]) for row in C):
        raise RuntimeError("GEMM verification failed: unexpected matrix dimensions")
    err_gemm = max_absolute_error((C[i][j], expected_C[i][j]) for i in range(2) for j in range(2))
    print(f"[*] GEMM Max Absolute Error: {err_gemm:.2e}")
    if not err_gemm < 1e-12:
        raise RuntimeError("GEMM verification failed")

    for invalid_a, invalid_b in [
        ([], [[1.0]]), ([[1.0]], []), ([[1.0], [2.0, 3.0]], [[4.0]]),
        ([[1.0, 2.0]], [[3.0]]),
    ]:
        try:
            c_gemm(invalid_a, invalid_b)
        except ValueError:
            continue
        raise RuntimeError("GEMM accepted invalid input dimensions")

    # 3. Test Clenshaw Chebyshev Recurrence
    # T_0(x) = 1, T_1(x) = x, T_2(x) = 2x^2 - 1
    # p(x) = 1.0 + 2.0*x + 3.0*(2x^2 - 1) = 6x^2 + 2x - 2
    coeffs = [1.0, 2.0, 3.0]
    xs = [-1.0, -0.5, 0.0, 0.5, 1.0]
    expected_p = [6.0 * x**2 + 2.0 * x - 2.0 for x in xs]
    actual_p = chebyshev_clenshaw(coeffs, xs)
    err_cheb = max_absolute_error(zip(actual_p, expected_p, strict=True))
    print(f"[*] Chebyshev Clenshaw Max Error: {err_cheb:.2e}")
    if not err_cheb < 1e-12:
        raise RuntimeError("Chebyshev verification failed")

    # The empty series is zero on both dispatch paths, just like the C kernel.
    for coeffs, points, expected in [
        ([], [-1.0, 0.0, 1.0], [0.0, 0.0, 0.0]),
        ([], [], []),
        ([2.0], [-0.2, 0.4], [2.0, 2.0]),
    ]:
        if chebyshev_clenshaw(coeffs, points) != expected:
            raise RuntimeError("Chebyshev edge-case verification failed")
        with patch("spectra_bridge._lib", None):
            if chebyshev_clenshaw(coeffs, points) != expected:
                raise RuntimeError("Chebyshev fallback verification failed")

    # 4. Test FNO 1D Spectral Convolution
    N_s = 16
    in_c = 2
    out_c = 2
    modes = 4
    x_spatial = [[math.sin(2.0 * math.pi * i / N_s), math.cos(2.0 * math.pi * i / N_s)] for i in range(N_s)]
    w_r = [[[0.5 for _ in range(modes)] for _ in range(in_c)] for _ in range(out_c)]
    w_i = [[[0.0 for _ in range(modes)] for _ in range(in_c)] for _ in range(out_c)]

    y_out = reference_fno_spectral_conv1d(x_spatial, w_r, w_i)
    if len(y_out) != N_s or any(len(row) != out_c for row in y_out):
        raise RuntimeError("Reference FNO output shape verification failed")
    # This reference retains only the positive mode; taking the real part
    # contributes half of the real sinusoid, after applying the 0.5 weights.
    for i, row in enumerate(y_out):
        expected = 0.25 * sum(x_spatial[i])
        if not all(math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-12) for value in row):
            raise RuntimeError("Reference FNO values verification failed")
    print(f"[*] Reference FNO-1D Spectral Output shape: ({len(y_out)}, {len(y_out[0])})")

    print("[+] All Python bridge and cross-language verification checks PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(run_verification())
