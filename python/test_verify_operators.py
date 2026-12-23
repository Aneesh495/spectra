"""The executable verification must reject bad operators even under python -O."""
from pathlib import Path
import subprocess
import sys
import unittest

from spectra_bridge import reference_fno_spectral_conv1d


class OperatorVerifier(unittest.TestCase):
    def test_optimized_interpreter_rejects_an_incorrect_gemm_result(self):
        python_dir = Path(__file__).resolve().parent
        code = (
            "import verify_operators as v; "
            "v.is_c_kernel_available = lambda: True; "
            "defect = lambda a, b: [[0.0, 0.0], [0.0, 0.0]]; "
            "from unittest.mock import patch; "
            "valid = v.c_gemm; "
            "v.c_gemm = lambda a, b: defect(a, b) if len(a) == len(b) == 2 and "
            "all(len(row) == 2 for row in a + b) else valid(a, b); "
            "raise SystemExit(v.run_verification())"
        )
        result = subprocess.run([sys.executable, "-O", "-c", code], cwd=python_dir,
                                capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("GEMM verification failed", result.stderr)
        self.assertNotIn("checks PASSED", result.stdout)


    def test_verifier_rejects_extra_gemm_rows_or_columns(self):
        python_dir = Path(__file__).resolve().parent
        for oversized in ([[19., 22.], [43., 50.], [0., 0.]],
                          [[19., 22., 0.], [43., 50., 0.]]):
            with self.subTest(oversized=oversized):
                code = (
                    "import verify_operators as v; v.is_c_kernel_available = lambda: True; "
                    "original = v.c_gemm; v.c_gemm = lambda a,b: "
                    + repr(oversized) + " if a == [[1.,2.],[3.,4.]] else original(a,b); "
                    "raise SystemExit(v.run_verification())"
                )
                result = subprocess.run([sys.executable, "-O", "-c", code], cwd=python_dir,
                                        capture_output=True, text=True, timeout=20)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("GEMM verification failed", result.stderr)
                self.assertNotIn("checks PASSED", result.stdout)

    def test_nonleading_nan_cannot_hide_in_maximum_error(self):
        python_dir = Path(__file__).resolve().parent
        for name, broken, error in [
            ("GEMM", "v.c_gemm = lambda a,b: [[19.,float('nan')],[43.,50.]] if a == [[1.,2.],[3.,4.]] else valid(a,b); ",
             "GEMM verification failed"),
            ("Chebyshev", "v.chebyshev_clenshaw = lambda c,x: [2.,float('nan'),-2.,0.5,6.] if len(c) == 3 else original(c,x); ",
             "Chebyshev verification failed"),
        ]:
            with self.subTest(name=name):
                code = ("import verify_operators as v; v.is_c_kernel_available = lambda: True; "
                        "valid = lambda a,b: (_ for _ in ()).throw(ValueError()); "
                        "original = v.chebyshev_clenshaw; "
                        "v.c_gemm = lambda a,b: [[19.,22.],[43.,50.]] if a == [[1.,2.],[3.,4.]] else valid(a,b); "
                        + broken + "raise SystemExit(v.run_verification())")
                result = subprocess.run([sys.executable, "-O", "-c", code], cwd=python_dir,
                                        capture_output=True, text=True, timeout=20)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(error, result.stderr)
                self.assertNotIn("checks PASSED", result.stdout)

    def test_optimized_verifier_rejects_correct_shape_wrong_fourier_values(self):
        python_dir = Path(__file__).resolve().parent
        code = (
            "import verify_operators as v; "
            "v.is_c_kernel_available = lambda: True; "
            "v.reference_fno_spectral_conv1d = lambda x, wr, wi: "
            "[[0.0] * len(wr) for _ in x]; "
            "raise SystemExit(v.run_verification())"
        )
        result = subprocess.run([sys.executable, "-O", "-c", code], cwd=python_dir,
                                capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Reference FNO values verification failed", result.stderr)
        self.assertNotIn("checks PASSED", result.stdout)


class ReferenceInputContract(unittest.TestCase):
    def test_rejects_ragged_samples_and_incompatible_weight_shapes(self):
        samples = [[1.0], [2.0], [3.0], [4.0]]
        weights = [[[1.0, 0.0]]]
        bad_cases = [
            ([], weights, weights),
            ([[1.0], [2.0, 3.0]], weights, weights),
            (samples, [[[1.0], [2.0]]], weights),
            (samples, weights, [[[1.0, 0.0, 0.0]]]),
            (samples, [], []),
        ]
        for x, real, imag in bad_cases:
            with self.subTest(x=x, real=real, imag=imag):
                with self.assertRaisesRegex(ValueError, "spatial input|weights"):
                    reference_fno_spectral_conv1d(x, real, imag)

    def test_zero_modes_and_single_dc_mode(self):
        samples = [[2.0], [2.0], [2.0], [2.0]]
        self.assertEqual(reference_fno_spectral_conv1d(samples, [[[]]], [[[]]]),
                         [[0.0]] * 4)
        for row in reference_fno_spectral_conv1d(samples, [[[0.5]]], [[[0.0]]]):
            self.assertAlmostEqual(row[0], 1.0)


if __name__ == "__main__":
    unittest.main()
