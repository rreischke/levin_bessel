"""Tests for the ratio cap (max_ratio), the non-oscillatory quadrature (non_oscillatory), the
resolution check of the integrand on every subinterval, and integrals starting at x = 0."""

import numpy as np
import pylevin as levin
import pytest
from scipy.integrate import quad, trapezoid
from scipy.interpolate import CubicSpline
from scipy.special import jv, spherical_jn


def integrate_single(bessel_type, x, f, k, ell, rel_acc, calls=1, **options):
    lp = levin.pylevin(bessel_type, x, f[:, None], True, True, 1)
    lp.set_levin(8, 32, rel_acc, True, False, 0.0, **options)
    result = np.zeros((len(k), 1))
    results = []
    for _ in range(calls):
        lp.levin_integrate_bessel_single(x[0] * np.ones_like(k), x[-1] * np.ones_like(k), k,
                                         np.full(k.shape, ell), result)
        results.append(result[:, 0].copy())
    return results


@pytest.mark.parametrize("bessel_type", [0, 1])
def test_ell_zero_at_small_k(bessel_type):
    """int_0^inf x^(nu+1) e^(-x^2/2) J_nu(kx) dx = k^nu e^(-k^2/2), here for ell = 0.

    For k (b - a) <~ 1 Levin's collocation matrix is nearly singular; without the
    non-oscillatory quadrature the result was off by O(1).
    """
    x = np.geomspace(1e-5, 20, 1000)
    k = np.geomspace(1e-2, 15, 200)
    if bessel_type == 0:
        f, exact = x ** 2 * np.exp(-x ** 2 / 2), np.sqrt(np.pi / 2) * np.exp(-k ** 2 / 2)
    else:
        f, exact = x * np.exp(-x ** 2 / 2), np.exp(-k ** 2 / 2)
    result = integrate_single(bessel_type, x, f, k, 0, 1e-6)[0]
    assert np.max(np.abs(result - exact)) < 1e-6 * np.max(np.abs(exact))


def test_no_false_convergence():
    """Without the ratio cap, ~9% of these integrals reported convergence while off by up to 1e-2."""
    x = np.geomspace(1e-5, 100, 100)
    f = x ** 3 + x ** 2 + x
    k = np.geomspace(0.5, 5, 60)
    lp = levin.pylevin(0, x, f[:, None], True, True, 1)
    lp.set_levin(32, 200, 1e-12, True, False, 0.0, max_ratio=1.5)
    truth = np.zeros((len(k), 1))
    lp.levin_integrate_bessel_single(x[0] * np.ones_like(k), x[-1] * np.ones_like(k), k, np.full(k.shape, 5), truth)
    scale = np.abs(truth).max()
    fixed = integrate_single(0, x, f, k, 5, 1e-4)[0]
    old = integrate_single(0, x, f, k, 5, 1e-4, max_ratio=0.0, non_oscillatory=0.0)[0]
    assert np.max(np.abs(fixed - truth[:, 0])) < 1e-4 * scale
    assert np.max(np.abs(old - truth[:, 0])) > 1e-3 * scale


def test_repeat_calls_consistent():
    """Repeat calls evaluate the quadrature rules stored by the first call (store_first_call) or,
    with store_first_call = False, by the second call, which solves the final pieces again.

    Previously the stored rule differed from call 1 by ~6e-5 here: on the tiny pieces around
    the narrow bump Levin's matrix is nearly singular. Pieces with k dx < 0.5 now
    use interpolatory quadrature; the rest (cond ~1e12) agree to ~1e-9.
    """
    x = np.geomspace(1e-5, 20, 1000)
    f = x ** 7 * np.exp(-x ** 2 / 2) * (1 + 3 * np.exp(-((x - 3) / 0.1) ** 2))
    k = np.geomspace(1e-2, 15, 200)
    first, second, third = integrate_single(0, x, f, k, 5, 1e-4, calls=3)
    scale = np.abs(first).max()
    assert np.max(np.abs(second - first)) < 1e-7 * scale
    np.testing.assert_array_equal(third, second)
    first, second, third = integrate_single(0, x, f, k, 5, 1e-4, calls=3, store_first_call=False)
    assert np.max(np.abs(second - first)) < 1e-12 * scale
    assert np.max(np.abs(third - first)) < 1e-7 * scale


@pytest.mark.parametrize("amplitude", [0.05, 0.2])
def test_unresolved_wiggles_are_refined(amplitude):
    """xi_0(s) for a power spectrum with BAO-like wiggles, sampled on 1024 wavenumbers.

    The pieces from the ratio cap are wide in k. With 16 collocation points on such a
    piece, I_16 and I_8 agreed while both missed the wiggles, so the bisection stopped
    with errors of 2e-3 (amplitude 0.05) to 7e-3 (amplitude 0.2). Pieces on which the
    part of the integrand the collocation points do not resolve is part of the error.
    """
    k = np.logspace(-4, 1, 2**10)
    s = np.linspace(2e-1, 3e2, 80)
    fit = (s > 20) & (s < 250)
    def spectrum(k):
        smooth = k**0.96 / (1 + (k / 0.015)**2)**1.5 / (1 + (k / 2)**2)
        return smooth * (1 + amplitude * np.sin(150 * k) * np.exp(-(k / 0.2)**2))
    k_dense = np.geomspace(k[0], k[-1], 200001)
    direct = np.array([trapezoid(k_dense**2 * spectrum(k_dense) * spherical_jn(0, k_dense * s_i), k_dense) for s_i in s])
    lp = levin.pylevin(0, k, (k**2 * spectrum(k))[:, None], True, False, 1)
    lp.set_levin(16, 32, 1e-4, True, False)
    result = np.zeros((len(s), 1))
    lp.levin_integrate_bessel_single(np.full(len(s), k[0]), np.full(len(s), k[-1]), s, np.zeros(len(s), int), result)
    error = np.abs(s**2 * (result[:, 0] - direct))[fit]
    assert np.max(error) < 3e-4 * np.max(np.abs(s**2 * direct)[fit])


@pytest.mark.parametrize("n_col", [8, 16])
def test_unresolved_error_enters_budget(n_col):
    """xi_ell(s), ell = 0, 2, 4, for a power spectrum with BAO-like wiggles at tol_rel 1e-3.

    The pieces cancel strongly (sum |piece| ~ 30 |xi|) near the resonance s ~ 150, so a
    residual of the integrand far below tol_rel max|f| still spoils the integral. A test of
    the Chebyshev coefficients against the size of f accepted errors of 2e-2 (n_col 8) and
    5e-2 (n_col 16) without a warning. The unresolved part, times the integral of the Bessel
    envelope, is now part of the error estimate.
    """
    k = np.logspace(-4, 1, 256)
    s = np.linspace(2e-1, 3e2, 80)
    def spectrum(k):
        smooth = k**0.96 / (1 + (k / 0.015)**2)**1.5 / (1 + (k / 2)**2)
        return smooth * (1 + 0.05 * np.sin(150 * k) * np.exp(-(k / 0.2)**2))
    integrand = k**2 * spectrum(k)
    # the reference integrates the same spline as pylevin
    k_dense = np.geomspace(k[0], k[-1], 400001)
    f_dense = CubicSpline(np.log(k), integrand)(np.log(k_dense))
    for ell in (0, 2, 4):
        lp = levin.pylevin(0, k, integrand[:, None], True, False, 1)
        lp.set_levin(n_col, 32, 1e-3, True, False)
        w = [f_dense * spherical_jn(ell, k_dense * s_i) for s_i in s]
        direct = np.array([trapezoid(w_i, k_dense) for w_i in w])
        absolute = np.array([trapezoid(np.abs(w_i), k_dense) for w_i in w])
        result = np.zeros((len(s), 1))
        lp.levin_integrate_bessel_single(np.full(len(s), k[0]), np.full(len(s), k[-1]), s, np.full(len(s), ell), result)
        # leave out the zero crossings, where |xi| < 1e-3 int |f j_ell|
        measurable = np.abs(direct) > 1e-3 * absolute
        assert np.max(np.abs(result[measurable, 0] / direct[measurable] - 1)) < 3e-3


@pytest.mark.parametrize("ell", [1, 2])
def test_cylindrical_negative_x(ell):
    """int J_ell(s k) f(k) dk for the wiggle spectrum of the test above, on k > 0 and mirrored to k < 0.

    The error estimate uses an envelope of |J_ell|, which was zero for negative arguments, so the
    unresolved part of f did not count there and the results for ell = 1, 2 were wrong by O(1)
    (the ratio cap does not apply to x < 0 either). J_ell(-z) = (-1)^ell J_ell(z).
    """
    k = np.logspace(-4, 1, 256)
    s = np.linspace(2e-1, 3e2, 80)
    def spectrum(k):
        smooth = k**0.96 / (1 + (k / 0.015)**2)**1.5 / (1 + (k / 2)**2)
        return smooth * (1 + 0.05 * np.sin(150 * k) * np.exp(-(k / 0.2)**2))
    integrand = k**2 * spectrum(k)
    # x < 0 rules out logx, so the reference integrates the spline in k, as pylevin does on both grids
    k_dense = np.geomspace(k[0], k[-1], 200001)
    f_dense = CubicSpline(k, integrand)(k_dense)
    w = [f_dense * jv(ell, k_dense * s_i) for s_i in s]
    direct = np.array([trapezoid(w_i, k_dense) for w_i in w])
    measurable = np.abs(direct) > 1e-3 * np.array([trapezoid(np.abs(w_i), k_dense) for w_i in w])
    for grid, values, sign in ((k, integrand, 1), (-k[::-1], integrand[::-1], (-1)**ell)):
        lp = levin.pylevin(1, grid, values[:, None], False, False, 1)
        lp.set_levin(8, 32, 1e-3, False, False)
        result = np.zeros((len(s), 1))
        lp.levin_integrate_bessel_single(np.full(len(s), grid[0]), np.full(len(s), grid[-1]), s, np.full(len(s), ell), result)
        assert np.max(np.abs(sign * result[measurable, 0] / direct[measurable] - 1)) < 5e-3


@pytest.mark.parametrize("integral_type", range(6))
def test_interval_starting_at_zero(integral_type):
    """int_0^12 (1 + x) times one, two or three Bessel functions against scipy's quad.

    The collocation nodes include x = A, where the ODE coefficients diverge like 1/x, so the
    result was NaN for x_min = 0. Pieces from x = 0 now end at the turning point and use
    interpolatory quadrature.
    """
    x = np.linspace(0.0, 12.0, 500)
    k = np.array([0.7, 4.0, 30.0])
    ell = np.array([0, 3, 12])
    if integral_type < 2:
        ks, ells = (k,), (ell,)
    elif integral_type < 4:
        ks, ells = (k, 1.3 * k), (ell, ell + 1)
    else:
        ks, ells = (k / 3, k / 2, k), (ell, ell, ell)
    bessel = spherical_jn if integral_type % 2 == 0 else jv
    lp = levin.pylevin(integral_type, x, (1.0 + x)[:, None], False, False, 1)
    lp.set_levin(14, 32, 1e-8, True, False)
    integrate = [lp.levin_integrate_bessel_single, lp.levin_integrate_bessel_double, lp.levin_integrate_bessel_triple][integral_type // 2]
    result = np.zeros((len(k), 1))
    integrate(np.zeros(len(k)), np.full(len(k), x[-1]), *ks, *ells, result)
    def product(i):
        return lambda s: (1 + s) * np.prod([bessel(l[i], k_j[i] * s) for k_j, l in zip(ks, ells)])
    reference = [quad(product(i), 0, x[-1], limit=5000, epsabs=1e-15, epsrel=1e-13)[0] for i in range(len(k))]
    np.testing.assert_allclose(result[:, 0], reference, rtol=1e-9, atol=0)


@pytest.mark.parametrize("integral_type", [1, 3, 5])
def test_cylindrical_interval_crossing_zero(integral_type):
    """Cylindrical Bessel functions are defined for negative arguments, so intervals across x = 0
    stay allowed (spherical ones raise, see test_repeat_calls.test_invalid_arguments_raise)."""
    x = np.linspace(-6.0, 12.0, 500)
    n_bessel = integral_type // 2 + 1
    lp = levin.pylevin(integral_type, x, (1.0 + x ** 2)[:, None], False, False, 1)
    lp.set_levin(14, 32, 1e-8, True, False)
    integrate = [lp.levin_integrate_bessel_single, lp.levin_integrate_bessel_double, lp.levin_integrate_bessel_triple][integral_type // 2]
    result = np.zeros((1, 1))
    integrate(np.array([x[0]]), np.array([x[-1]]), *([np.array([4.0])] * n_bessel), *([np.array([3])] * n_bessel), result)
    reference = quad(lambda s: (1 + s ** 2) * jv(3, 4.0 * s) ** n_bessel, x[0], x[-1], limit=5000, epsabs=1e-15, epsrel=1e-13)[0]
    np.testing.assert_allclose(result[0, 0], reference, rtol=1e-9, atol=0)
