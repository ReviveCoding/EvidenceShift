import ctypes as ct
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DOUBLE = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
INTEGER = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")


class NativeKernelsTest(unittest.TestCase):
    def test_single_job_with_expired_deadline(self):
        solve = ct.CDLL(str(ROOT / "es_run38/cache/policy_tree.so")).solve
        solve.argtypes = [ct.c_int, ct.c_int, DOUBLE, DOUBLE, DOUBLE, DOUBLE]
        solve.restype = None
        result = np.full(5, np.nan)
        # No time to work, no recharge, and a positive measurement fee.
        solve(1, 1, np.array([4., 0., 1., 0.]), np.array([3.]), np.array([1.]), result)
        np.testing.assert_allclose(result[:4], [20., 0., 0., 0.], rtol=0, atol=1e-12)
        self.assertGreater(result[4], 0)

    def test_euler_status_at_threshold_and_at_horizon(self):
        simulate = ct.CDLL(str(ROOT / "es_standard/work/progpy_euler.so")).run_euler
        simulate.argtypes = [ct.c_int, DOUBLE, DOUBLE, DOUBLE, DOUBLE, DOUBLE,
                             ct.c_int, ct.c_int, DOUBLE, INTEGER]
        simulate.restype = None
        # At zero current with equal bulk and surface concentrations, voltage stays at 4 V.
        params = np.ones(21)
        params[13:16] = [300., 0., 4.]
        params[20] = 3.2
        state = np.array([[300., 0., 0., 0., .5, .5, .5, .5]] * 3)
        state[1, 1] = 1.  # Initial voltage is 3 V.
        state[2, 5] = 0.  # Invalid concentration.
        times = np.full(3, np.nan)
        status = np.full(3, -1, np.int32)
        coeffs = np.zeros(13)
        simulate(3, state, np.zeros(3), params, coeffs, coeffs, 1, 10, times, status)
        np.testing.assert_array_equal(status, [2, 1, 3])
        np.testing.assert_array_equal(times, [10., 0., 10.])
