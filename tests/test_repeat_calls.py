"""Tests for the stored integrals: repeat calls, get_quadrature, the integrand map and the spline."""

import warnings

import numpy as np
import pylevin
import pytest
from scipy.interpolate import CubicSpline

x = np.geomspace(1e-2, 60, 600)
M = 6


def integrands(x, width):
    return np.stack([x**2 * np.exp(-width * (1 + 0.1 * i) * x**2) * (1 + 0.3 * np.sin(0.2 * x + i)) + 1e-3
                     for i in range(3)], 1)


def integrate(levin, integral_type, result):
    bounds = (np.full(M, x[0]), np.full(M, x[-1]))
    ell = [np.array([0, 1, 3, 6, 10, 15]), np.array([1, 0, 2, 2, 3, 6]), np.array([0, 1, 1, 2, 3, 4])]
    k = [np.geomspace(0.05, 3, M), np.geomspace(0.07, 1.5, M), np.geomspace(0.1, 0.6, M)]
    if integral_type < 2:
        levin.levin_integrate_bessel_single(*bounds, k[0], ell[0], result)
    elif integral_type < 4:
        levin.levin_integrate_bessel_double(*bounds, k[0] / 1.5, k[1], ell[0], ell[1], result)
    else:
        levin.levin_integrate_bessel_triple(*bounds, k[0] / 3, k[1] / 2, k[2], ell[0], ell[1], ell[2], result)


@pytest.mark.parametrize("logy", [False, True])
@pytest.mark.parametrize("integral_type", [0, 1, 2, 4])
def test_quadrature_rule_reproduces_repeat_calls(integral_type, logy):
    """The exported rule does not depend on the integrand: applied to an updated integrand
    (on the same and on a new grid) it reproduces the repeat call."""
    levin = pylevin.pylevin(integral_type, x, integrands(x, 0.01), True, logy, 1)
    levin.set_levin(16, 32, 1e-8, True, False)
    result = np.zeros((M, 3))
    for _ in range(2):
        integrate(levin, integral_type, result)
    stored = levin.get_quadrature()
    for support, width in ((x, 0.015), (np.geomspace(0.9e-2, 61, 700), 0.02)):
        levin.update_integrand(support, integrands(support, width), True, logy)
        integrate(levin, integral_type, result)
        x_nodes, weights, offsets = levin.get_quadrature()
        for before, after in zip(stored, (x_nodes, weights, offsets)):
            np.testing.assert_array_equal(before, after)
        f_nodes = levin.get_integrand(x_nodes)
        from_rule = np.zeros_like(result)
        for p in range(len(offsets) - 1):
            integrand, variable = divmod(p, M)
            nodes = slice(offsets[p], offsets[p + 1])
            from_rule[variable, integrand] = weights[nodes] @ f_nodes[nodes, integrand]
        np.testing.assert_allclose(from_rule, result, rtol=0, atol=1e-13 * np.abs(result).max())


@pytest.mark.parametrize("logy", [False, True])
@pytest.mark.parametrize("integral_type", [0, 1, 2, 4])
def test_first_call_stores_the_rule_of_the_second(integral_type, logy):
    """With store_first_call, the first call stores the rule that the second call stores without it,
    and the first results are the same."""
    rules, firsts = [], []
    for store_first_call in (True, False):
        levin = pylevin.pylevin(integral_type, x, integrands(x, 0.01), True, logy, 1)
        levin.set_levin(16, 32, 1e-8, True, False, store_first_call=store_first_call)
        result = np.zeros((M, 3))
        integrate(levin, integral_type, result)
        firsts.append(result.copy())
        if not store_first_call:
            with pytest.raises(RuntimeError):
                levin.get_quadrature()
            integrate(levin, integral_type, result)
        rules.append(levin.get_quadrature())
    np.testing.assert_array_equal(firsts[0], firsts[1])
    for first_call, second_call in zip(*rules):
        np.testing.assert_array_equal(first_call, second_call)


def test_set_levin_starts_again():
    """set_levin discards the subintervals and the rules: the next call equals a new instance with the
    new settings, also for store_first_call, and get_quadrature waits for that call."""
    result, fresh = np.zeros((M, 3)), np.zeros((M, 3))
    levin = pylevin.pylevin(0, x, integrands(x, 0.01), True, False, 1)
    levin.set_levin(8, 32, 1e-4, True, False)
    for _ in range(2):
        integrate(levin, 0, result)
    for store_first_call in (True, False):
        levin.set_levin(16, 32, 1e-8, True, False, store_first_call=store_first_call)
        with pytest.raises(RuntimeError):
            levin.get_quadrature()
        new = pylevin.pylevin(0, x, integrands(x, 0.01), True, False, 1)
        new.set_levin(16, 32, 1e-8, True, False, store_first_call=store_first_call)
        for call in range(2):
            integrate(levin, 0, result)
            integrate(new, 0, fresh)
            np.testing.assert_array_equal(result, fresh)
        for before, after in zip(levin.get_quadrature(), new.get_quadrature()):
            np.testing.assert_array_equal(before, after)


def test_switch_between_linear_and_log_y():
    """An integrand that stops being positive is interpolated linearly from then on (and back):
    the repeat calls still evaluate the stored rule, on rebuilt tables."""
    levin = pylevin.pylevin(0, x, integrands(x, 0.01), True, True, 1)
    levin.set_levin(16, 32, 1e-8, True, False)
    result = np.zeros((M, 3))
    integrate(levin, 0, result)
    x_nodes, weights, offsets = levin.get_quadrature()
    for f in (integrands(x, 0.015) - 2e-3, integrands(x, 0.02)):
        levin.update_integrand(x, f, True, True)
        integrate(levin, 0, result)
        f_nodes = levin.get_integrand(x_nodes)
        from_rule = np.zeros_like(result)
        for p in range(len(offsets) - 1):
            integrand, variable = divmod(p, M)
            nodes = slice(offsets[p], offsets[p + 1])
            from_rule[variable, integrand] = weights[nodes] @ f_nodes[nodes, integrand]
        np.testing.assert_allclose(from_rule, result, rtol=0, atol=1e-13 * np.abs(result).max())


@pytest.mark.parametrize("integral_type", [0, 2, 4])
def test_threads_store_the_same_rule(integral_type):
    """The first call stores the rules on per-thread buffers: 4 threads give the results and rules of 1."""
    results, rules = [], []
    for nthread in (1, 4):
        levin = pylevin.pylevin(integral_type, x, integrands(x, 0.01), True, False, nthread)
        levin.set_levin(16, 32, 1e-8, True, False)
        result = np.zeros((M, 3))
        integrate(levin, integral_type, result)
        integrate(levin, integral_type, result)
        results.append(result)
        rules.append(levin.get_quadrature())
    np.testing.assert_array_equal(results[0], results[1])
    for one, four in zip(*rules):
        np.testing.assert_array_equal(one, four)


def test_integrand_map_matches_separate_instances():
    """One diagonal instance with an integrand map equals one diagonal instance per multipole."""
    k = np.array([0.1, 0.7, 2.0])
    ells = np.array([0, 4, 12])
    mapped = pylevin.pylevin(0, x, integrands(x, 0.01), True, False, 1, True)
    mapped.set_levin(16, 32, 1e-8, True, False)
    separate = [pylevin.pylevin(0, x, integrands(x, 0.01), True, False, 1, True) for _ in ells]
    for levin in separate:
        levin.set_levin(16, 32, 1e-8, True, False)
    bounds = (np.full(3 * len(ells), x[0]), np.full(3 * len(ells), x[-1]))
    for call in range(3):
        if call == 2:
            for levin in [mapped] + separate:
                levin.update_integrand(x, integrands(x, 0.015), True, False)
        result_mapped = np.zeros(3 * len(ells))
        mapped.levin_integrate_bessel_single(*bounds, np.tile(k, len(ells)), np.repeat(ells, 3), result_mapped,
                                             integrand=np.tile(np.arange(3), len(ells)))
        for i, (levin, ell) in enumerate(zip(separate, ells)):
            result = np.zeros(3)
            levin.levin_integrate_bessel_single(bounds[0][:3], bounds[1][:3], k, np.full(3, ell), result)
            np.testing.assert_array_equal(result_mapped[3 * i:3 * i + 3], result)


@pytest.mark.parametrize("logy", [False, True])
def test_spline_matches_scipy(logy):
    """The integrand is the not-a-knot cubic spline of scipy.interpolate.CubicSpline (in log x)."""
    rng = np.random.default_rng(3)
    for support in (np.geomspace(1e-3, 120, 301), np.sort(np.exp(rng.uniform(np.log(1e-3), np.log(120), 301)))):
        f = integrands(support, 0.01)
        levin = pylevin.pylevin(0, support, f, True, logy, 1)
        x_eval = np.geomspace(support[0], support[-1], 5001)
        expected = CubicSpline(np.log(support), np.log(f) if logy else f)(np.log(x_eval))
        expected = np.exp(expected) if logy else expected
        np.testing.assert_allclose(levin.get_integrand(x_eval), expected, rtol=1e-12, atol=1e-14 * np.abs(expected).max())


@pytest.mark.parametrize("nthread", [1, 4])
def test_update_integrand_grid_changes(nthread):
    """update_integrand skips the checks and logs for a bit-identical grid with the same logx; every
    other grid (a different one, the old one again, the same values with logx flipped) is rebuilt,
    and a rejected grid keeps the previous state."""
    n_integrand = 7
    def f_of(grid, width):
        return np.stack([grid**2 * np.exp(-width * (1 + 0.1 * i) * grid**2) * (1 + 0.3 * np.sin(0.2 * grid + i)) + 1e-3
                         for i in range(n_integrand)], 1)
    levin = pylevin.pylevin(0, x, f_of(x, 0.01), True, False, nthread)
    levin.set_levin(16, 32, 1e-8, True, False)
    result = np.zeros((M, n_integrand))
    integrate(levin, 0, result)
    x_nodes, weights, offsets = levin.get_quadrature()
    other = np.geomspace(1.1e-2, 60, len(x))
    x_eval = np.geomspace(other[0], x[-1], 2001)  # inside both grids (outside, the integrand is 0)

    def check(grid, f, logx):
        integrate(levin, 0, result)
        t = np.log if logx else (lambda v: v)
        np.testing.assert_allclose(levin.get_integrand(x_eval), CubicSpline(t(grid), f)(t(x_eval)), rtol=1e-12,
                                   atol=1e-14 * np.abs(f).max())
        f_nodes = levin.get_integrand(x_nodes)
        from_rule = np.zeros_like(result)
        for p in range(len(offsets) - 1):
            integrand, variable = divmod(p, M)
            from_rule[variable, integrand] = weights[offsets[p]:offsets[p + 1]] @ f_nodes[offsets[p]:offsets[p + 1], integrand]
        np.testing.assert_allclose(from_rule, result, rtol=0, atol=1e-13 * np.abs(result).max())
        return result.copy()

    for grid, width, logx in ((x.copy(), 0.015, True), (other, 0.02, True), (x, 0.012, True), (x, 0.012, False),
                              (x, 0.018, False)):
        f = f_of(grid, width)
        levin.update_integrand(grid, f, logx, False)
        expected = check(grid, f, logx)
    for bad in (np.where(np.arange(len(x)) == 5, np.nan, x), x[::-1].copy()):
        with pytest.raises(ValueError):
            levin.update_integrand(bad, f_of(x, 0.03), True, False)
    np.testing.assert_array_equal(check(x, f_of(x, 0.018), False), expected)


def test_invalid_arguments_raise():
    f = integrands(x, 0.01)
    full = pylevin.pylevin(0, x, f, True, False, 1)
    diagonal = pylevin.pylevin(0, x, f, True, False, 1, True)
    bounds = (np.full(3, x[0]), np.full(3, x[-1]))
    k = np.array([0.1, 0.7, 2.0])
    with pytest.raises(ValueError):
        full.levin_integrate_bessel_single(*bounds, k, np.array([0, -1, 2]), np.zeros((3, 3)))
    with pytest.raises(ValueError):
        full.levin_integrate_bessel_single(*bounds, k, np.arange(3), np.zeros((3, 3)), integrand=np.zeros(3, int))
    with pytest.raises(ValueError):
        diagonal.levin_integrate_bessel_single(*bounds, k, np.arange(3), np.zeros(3), integrand=np.full(3, 3))
    # spherical Bessel functions need k x >= 0 (otherwise gsl aborts and boost terminates)
    with pytest.raises(ValueError, match="x_min"):
        full.levin_integrate_bessel_single(np.full(3, -1.0), bounds[1], k, np.arange(3), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="k must"):
        full.levin_integrate_bessel_single(*bounds, -k, np.arange(3), np.zeros((3, 3)))
    double = pylevin.pylevin(2, x, f, True, False, 1)
    with pytest.raises(ValueError, match="k_2"):
        double.levin_integrate_bessel_double(*bounds, k, -k, np.arange(3), np.arange(3), np.zeros((3, 3)))
    triple = pylevin.pylevin(4, x, f, True, False, 1)
    with pytest.raises(ValueError, match="x_max"):
        triple.levin_integrate_bessel_triple(bounds[0], np.full(3, np.nan), k, k, k, np.arange(3), np.arange(3), np.arange(3), np.zeros((3, 3)))
    # reversed bounds used to return 0 silently, for every type; equal bounds are a zero integral
    reversed_bounds = (np.array([x[0], x[-1], x[0]]), np.array([x[-1], x[0], x[-1]]))
    with pytest.raises(ValueError, match="x_min must not be larger"):
        full.levin_integrate_bessel_single(*reversed_bounds, k, np.arange(3), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="x_min must not be larger"):
        pylevin.pylevin(3, x, f, True, False, 1).levin_integrate_bessel_double(*reversed_bounds, k, k, np.arange(3), np.arange(3), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="x_min must not be larger"):
        pylevin.pylevin(5, x, f, True, False, 1).levin_integrate_bessel_triple(*reversed_bounds, k, k, k, np.arange(3), np.arange(3), np.arange(3), np.zeros((3, 3)))
    result = np.ones((3, 3))
    pylevin.pylevin(0, x, f, True, False, 1).levin_integrate_bessel_single(np.full(3, 1.0), np.full(3, 1.0), k, np.arange(3), result)
    np.testing.assert_array_equal(result, 0.0)
    with pytest.raises(RuntimeError):
        full.get_quadrature()
    with pytest.raises(ValueError):
        pylevin.pylevin(0, x[::-1], f, True, False, 1)
    with pytest.raises(ValueError):
        pylevin.pylevin(0, x, f[:, 0], True, False, 1)



@pytest.mark.parametrize("nthread", [1, 4])
def test_unconverged_integrals_warn_once(nthread):
    """With verbose, integrals stopped by the maximum number of bisections give one RuntimeWarning
    per call; later calls do not bisect. Without verbose, nothing is reported."""
    f = integrands(x, 0.01)
    k = np.geomspace(0.1, 50, 40)
    bounds = (np.full(k.size, x[0]), np.full(k.size, x[-1]))
    ell = np.full(k.size, 5)
    result = np.zeros((k.size, 3))
    levin = pylevin.pylevin(0, x, f, True, False, nthread)
    quiet = pylevin.pylevin(0, x, f, True, False, nthread)
    quiet.set_levin(8, 2, 1e-8, False, False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet.levin_integrate_bessel_single(*bounds, k, ell, result)
    levin.set_levin(8, 2, 1e-8, False, True)
    with pytest.warns(RuntimeWarning, match=f"^{k.size * 3} integrals did not reach") as record:
        levin.levin_integrate_bessel_single(*bounds, k, ell, result)
    assert len(record) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        levin.levin_integrate_bessel_single(*bounds, k, ell, result)
        converged = pylevin.pylevin(0, x, f, True, False, nthread)
        converged.set_levin(16, 64, 1e-6, False, False)
        converged.levin_integrate_bessel_single(*bounds, k, ell, result)


def test_default_arguments():
    """logx, logy and nthread default to False, False and all threads; set_levin's
    defaults are those the constructor uses, so keyword calls change only what they name."""
    f = integrands(x, 0.01)
    k = np.geomspace(0.1, 50, 20)
    bounds = (np.full(k.size, x[0]), np.full(k.size, x[-1]))
    ell = np.full(k.size, 5)
    default, explicit = np.zeros((k.size, 3)), np.zeros((k.size, 3))
    levin = pylevin.pylevin(0, x, f)
    levin.levin_integrate_bessel_single(*bounds, k, ell, default)
    reference = pylevin.pylevin(0, x, f, False, False, 1)
    reference.set_levin(8, 32, 1e-3, False, False)
    reference.levin_integrate_bessel_single(*bounds, k, ell, explicit)
    np.testing.assert_allclose(default, explicit, rtol=1e-12, atol=0)
    levin.set_levin(relative_accuracy_in=1e-6)
    reference.set_levin(8, 32, 1e-6, False, False)
    levin.levin_integrate_bessel_single(*bounds, k, ell, default)
    reference.levin_integrate_bessel_single(*bounds, k, ell, explicit)
    np.testing.assert_allclose(default, explicit, rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        pylevin.pylevin(0, x, f, nthread=0)
