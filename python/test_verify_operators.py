"""The executable verification must reject bad operators even under python -O."""
from pathlib import Path
import subprocess
import sys
import unittest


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


if __name__ == "__main__":
    unittest.main()
