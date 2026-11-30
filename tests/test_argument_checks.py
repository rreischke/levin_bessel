"""Calls that used to abort the interpreter, crash, or lose the result silently.

Each check runs in a subprocess, so that a regression fails its test instead of ending the
whole test run (gsl's abort, an exception inside an OpenMP region and a segfault all kill
the process)."""

import os
import subprocess
import sys

import numpy as np
import pylevin
import pytest

x = np.geomspace(1e-3, 50, 400)
f = (x * np.exp(-x / 10))[:, None]


def single(levin, k, result, ell=None):
    ell = np.zeros(len(k), int) if ell is None else ell
    levin.levin_integrate_bessel_single(np.full(len(k), x[0]), np.full(len(k), x[-1]), k, ell, result)


def run_isolated(name):
    """Runs the function `name` of this module in a new interpreter, with the same pylevin."""
    paths = [os.path.dirname(__file__), os.path.dirname(pylevin.__file__)]
    code = f"import sys; sys.path[:0] = {paths!r}; import test_argument_checks as t; t.{name}()"
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert process.returncode == 0, f"exit code {process.returncode}\n{process.stderr[-3000:]}"


def check_large_orders_underflow():
    # gsl's default error handler aborted on underflow, i.e. j_ell(k x) for large ell below k x ~ ell / 15
    # (ell = 300: k x < 21). The underflowed value 0 is right; compare with boost.
    for integral_type in (0, 1):
        results = []
        for super_accurate in (False, True):
            levin = pylevin.pylevin(integral_type, x, f, True, False, 1)
            levin.set_levin(8, 32, 1e-6, super_accurate, False)
            result = np.zeros((3, 1))
            single(levin, np.array([1e-2, 2.0, 10.0]), result, np.array([300, 300, 300]))
            results.append(result[:, 0])
        assert results[0][2] != 0.0
        np.testing.assert_allclose(results[0], results[1], rtol=1e-5, atol=0)


def check_result_shape():
    # result was indexed inside the parallel region, where the exception terminated the interpreter
    k = np.array([1.0, 2.0, 3.0])
    full = pylevin.pylevin(0, x, f, True, False, 2)
    diagonal = pylevin.pylevin(0, x, np.repeat(f, 3, 1), True, False, 2, True)
    for levin, result in ((full, np.zeros((2, 1))), (full, np.zeros(3)), (full, np.zeros((3, 2))), (diagonal, np.zeros((3, 1)))):
        with pytest.raises(ValueError, match="result must have shape"):
            single(levin, k, result)
    read_only = np.zeros((3, 1))
    read_only.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        single(full, k, read_only)
    # strided float64 views are written in place
    wide = np.zeros((3, 2))
    single(full, k, wide[:, :1])
    assert np.all(wide[:, 0] != 0) and np.all(wide[:, 1] == 0)


def check_result_dtype():
    # pybind11 converted other dtypes into a temporary copy, which got the results
    k = np.array([1.0, 2.0, 3.0])
    levin = pylevin.pylevin(0, x, f, True, False, 1)
    for result in (np.zeros((3, 1), np.float32), np.zeros((3, 1), int), [[0.0], [0.0], [0.0]]):
        with pytest.raises(TypeError, match="float64"):
            single(levin, k, result)


def check_repeat_call_size():
    # more integrals than in the first call read past the stored rules (segfault), fewer
    # silently used the rules of the first ones
    levin = pylevin.pylevin(0, x, f, True, False, 1)
    single(levin, np.array([1.0, 2.0, 3.0]), np.zeros((3, 1)))
    for count in (50, 2):
        with pytest.raises(ValueError, match="same as in the first call"):
            single(levin, np.linspace(1, 3, count), np.zeros((count, 1)))
    # set_levin starts again, so then any number is fine
    levin.set_levin()
    result = np.zeros((50, 1))
    single(levin, np.linspace(1, 3, 50), result)
    assert np.all(result != 0)


def check_invalid_settings():
    # both ended in gsl aborts (a singular matrix, a permutation of length 0)
    with pytest.raises(ValueError, match="type must be"):
        pylevin.pylevin(6, x, f, True, False, 1)
    levin = pylevin.pylevin(0, x, f, True, False, 1)
    for n_col in (0, 2, 3):
        with pytest.raises(ValueError, match="n_col_in"):
            levin.set_levin(n_col, 32, 1e-3, False, False)
    # a rejected set_levin keeps the previous settings
    result = np.zeros((1, 1))
    single(levin, np.ones(1), result)
    assert np.isfinite(result).all() and result[0, 0] != 0


@pytest.mark.parametrize("integral_type", [1, 3, 5])
def test_non_finite_arguments_raise(integral_type):
    """Cylindrical types allow negative x, so no non-negativity check caught NaN: NaN bounds gave 0
    and infinite ones NaN. -ffast-math lets the compiler drop comparisons with NaN, so the check
    tests the bits."""
    grid = np.linspace(-5, 50, 400)
    levin = pylevin.pylevin(integral_type, grid, np.exp(-grid / 10)[:, None], False, False, 1)
    count = integral_type // 2 + 1
    integrate = [levin.levin_integrate_bessel_single, levin.levin_integrate_bessel_double, levin.levin_integrate_bessel_triple][count - 1]
    finite = dict(x_min=np.zeros(1), x_max=np.full(1, 5.0), k=np.ones(1))
    for name, bad in (("x_min", np.nan), ("x_max", np.nan), ("x_max", np.inf), ("x_min", -np.inf), ("k", np.nan), ("k", np.inf)):
        values = {**finite, name: np.full(1, bad)}
        k_name = "k" if count == 1 else "k_1"
        with pytest.raises(ValueError, match=f"{k_name if name == 'k' else name} must be finite"):
            integrate(values["x_min"], values["x_max"], *[values["k"]] + [np.ones(1)] * (count - 1),
                      *[np.zeros(1, int)] * count, np.zeros((1, 1)))
    result = np.zeros((1, 1))
    integrate(finite["x_min"], finite["x_max"], *[np.ones(1)] * count, *[np.zeros(1, int)] * count, result)
    assert np.isfinite(result).all() and result[0, 0] != 0


def test_non_finite_grid_raises():
    f_grid = np.ones((5, 1))
    for grid, logx in ((np.array([1.0, 2, 3, 4, np.inf]), False), (np.array([1.0, 2, np.nan, 4, 5]), False),
                       (np.array([0.0, 1, 2, 3, 4]), True), (np.array([-1.0, 1, 2, 3, 4]), True)):
        with pytest.raises(ValueError, match="x must be finite"):
            pylevin.pylevin(1, grid, f_grid, logx, False, 1)


@pytest.mark.parametrize("name", ["check_large_orders_underflow", "check_result_shape", "check_result_dtype",
                                  "check_repeat_call_size", "check_invalid_settings"])
def test_isolated(name):
    run_isolated(name)
