"""The derivative argument: j_ell^(d)(k x) for d = 1, 2, against a brute-force quadrature with
scipy, the identity j'' = a j_(ell-2) + b j_ell + c j_(ell+2), repeat calls and the stored rules."""

import numpy as np
import pylevin
import pytest
from scipy.special import jv, jvp, spherical_jn

x = np.geomspace(1e-3, 200, 3000)


def integrand(x, width=0.004, phase=0.0):
    return x**2 * np.exp(-width * x**2) * (1 + 0.3 * np.sin(0.2 * x + phase)) + 1e-3


def identity_coefficients(ell):
    ell = np.asarray(ell, float)
    a = ell * (ell - 1) / ((2 * ell - 1) * (2 * ell + 1))
    b = -(2 * ell**2 + 2 * ell - 1) / ((2 * ell - 1) * (2 * ell + 3))
    c = (ell + 1) * (ell + 2) / ((2 * ell + 1) * (2 * ell + 3))
    return a, b, c


def bessel_derivative(spherical, ell, order, z):
    if not spherical:
        return jvp(ell, z, order) if order else jv(ell, z)
    if order < 2:
        return spherical_jn(ell, z, derivative=order == 1)
    a, b, c = identity_coefficients(ell)
    return (a * spherical_jn(ell - 2, z) if ell >= 2 else 0.0) + b * spherical_jn(ell, z) + c * spherical_jn(ell + 2, z)


def brute_force(levin, a, b, k, ell, order, spherical, i_integrand=0):
    """Gauss-Legendre on panels of width <= 1/max(k); returns the integral and the integral of |.|."""
    nodes, weights = np.polynomial.legendre.leggauss(24)
    edges = np.linspace(a, b, int(np.ceil((b - a) * max(k))) + 65)
    half = 0.5 * np.diff(edges)[:, None]
    xs = (half * nodes + 0.5 * (edges[1:] + edges[:-1])[:, None]).ravel()
    ws = (half * weights).ravel()
    values = levin.get_integrand(xs)[:, i_integrand]
    for k_n, ell_n, order_n in zip(k, ell, order):
        values = values * bessel_derivative(spherical, ell_n, order_n, k_n * xs)
    return ws @ values, ws @ np.abs(values)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("x_min", [0.0, 3.0])
@pytest.mark.parametrize("integral_type", [0, 1])
def test_single_against_brute_force_and_repeat_calls(integral_type, x_min, order):
    """First and repeat call (new integrand), and the exported rule, for orders up to 300 and
    x_min = 0 (smooth path at the origin, where the Levin coefficients diverge)."""
    ell = np.tile([0, 1, 2, 5, 30, 120, 300], 2)
    k = np.repeat([1.0, 20.0], 7)
    M = len(ell)
    bounds = (np.full(M, x_min), np.full(M, 150.0))
    levin = pylevin.pylevin(integral_type, x, integrand(x)[:, None], False, False, 2, True)
    levin.set_levin(8, 32, 1e-7, False, False)
    result = np.zeros(M)
    for width, phase in ((0.004, 0.0), (0.006, 1.0)):
        levin.update_integrand(x, integrand(x, width, phase)[:, None], False, False)
        levin.levin_integrate_bessel_single(*bounds, k, ell, result, np.zeros(M, int), np.full(M, order))
        for i in range(M):
            reference, scale = brute_force(levin, x_min, 150.0, [k[i]], [ell[i]], [order], integral_type == 0)
            assert abs(result[i] - reference) < 1e-6 * scale, (i, result[i], reference)
    x_nodes, weights, offsets = levin.get_quadrature()
    f_nodes = levin.get_integrand(x_nodes)[:, 0]
    from_rule = np.add.reduceat(weights * f_nodes, offsets[:-1])
    np.testing.assert_allclose(from_rule, result, rtol=0, atol=1e-13 * np.abs(result).max())


@pytest.mark.parametrize("integral_type", [2, 3])
def test_double_against_brute_force(integral_type):
    """Every pair of orders, non-diagonal mode with two integrands."""
    orders = np.array([(a, b) for a in range(3) for b in range(3)])
    M = len(orders)
    rng = np.random.default_rng(1)
    k_1, k_2 = np.geomspace(0.3, 8.0, M), np.geomspace(0.5, 8.5, M)[::-1]
    ell_1, ell_2 = rng.integers(0, 60, M), rng.integers(0, 60, M)
    f = np.stack([integrand(x), integrand(x, 0.006, 1.0)], 1)
    levin = pylevin.pylevin(integral_type, x, f, False, False, 2)
    levin.set_levin(8, 32, 1e-7, False, False)
    result = np.zeros((M, 2))
    levin.levin_integrate_bessel_double(np.full(M, 2.0), np.full(M, 150.0), k_1, k_2, ell_1, ell_2, result, None, orders)
    for i in range(M):
        for j in range(2):
            reference, scale = brute_force(levin, 2.0, 150.0, [k_1[i], k_2[i]], [ell_1[i], ell_2[i]], orders[i], integral_type == 2, j)
            assert abs(result[i, j] - reference) < 1e-6 * scale, (i, j, result[i, j], reference)


def test_triple_against_brute_force():
    orders = np.array([[2, 0, 1], [1, 1, 1], [0, 2, 2], [2, 2, 2]])
    M = len(orders)
    k = [np.full(M, 0.5), np.full(M, 1.1), np.full(M, 2.3)]
    ell = [np.array([3, 0, 10, 2])] * 3
    levin = pylevin.pylevin(4, x, integrand(x)[:, None], False, False, 2)
    levin.set_levin(8, 32, 1e-7, False, False)
    result = np.zeros((M, 1))
    levin.levin_integrate_bessel_triple(np.full(M, 1.0), np.full(M, 100.0), *k, *ell, result, None, orders)
    for i in range(M):
        reference, scale = brute_force(levin, 1.0, 100.0, [k_n[i] for k_n in k], [ell_n[i] for ell_n in ell], orders[i], True)
        assert abs(result[i, 0] - reference) < 1e-6 * scale


def test_second_derivative_matches_identity():
    """The use case: j_ell'' of a narrow kernel against three integrals over j_(ell-2), j_ell, j_(ell+2)."""
    ell, k = [a.ravel() for a in np.meshgrid(np.arange(2, 400, 37), np.geomspace(1e-3, 1.5, 40), indexing="ij")]
    M = len(ell)
    chi = np.linspace(1500, 3500, 2000)
    f = np.exp(-0.5 * ((chi - 2500) / 300) ** 2)[:, None]

    def integrate(ell, k, derivative):
        levin = pylevin.pylevin(0, chi, f, False, False, 2, True)
        levin.set_levin(8, 32, 1e-8, False, False)
        result = np.zeros(len(ell))
        n = len(ell)
        levin.levin_integrate_bessel_single(np.full(n, chi[0]), np.full(n, chi[-1]), k, ell, result, np.zeros(n, int), derivative)
        return result

    direct = integrate(ell, k, np.full(M, 2))
    parts = integrate(np.concatenate([ell - 2, ell, ell + 2]), np.tile(k, 3), None).reshape(3, M)
    a, b, c = identity_coefficients(ell)
    np.testing.assert_allclose(direct, a * parts[0] + b * parts[1] + c * parts[2], rtol=0, atol=1e-6 * np.abs(parts).max())


def test_zero_orders_are_no_derivative():
    ell, k = np.array([0, 2, 5, 40]), np.array([0.5, 1.0, 3.0, 2.0])
    results = []
    for derivative in (None, np.zeros(4, int)):
        levin = pylevin.pylevin(0, x, integrand(x)[:, None], False, False, 1)
        result = np.zeros((4, 1))
        levin.levin_integrate_bessel_single(np.full(4, 0.1), np.full(4, 150.0), k, ell, result, None, derivative)
        results.append(result)
    np.testing.assert_array_equal(*results)


def test_invalid_derivatives():
    M = 3
    args = (np.full(M, 0.1), np.full(M, 50.0), np.ones(M), np.array([0, 2, 5]))
    levin = pylevin.pylevin(0, x, integrand(x)[:, None], False, False, 1)
    result = np.zeros((M, 1))
    for wrong in (np.full(M, 3), np.full(M, -1), np.ones(M + 1, int)):
        with pytest.raises(ValueError):
            levin.levin_integrate_bessel_single(*args, result, None, wrong)
    levin.levin_integrate_bessel_single(*args, result, None, np.array([0, 1, 2]))
    for changed in (np.array([0, 2, 2]), None):
        with pytest.raises(ValueError, match="derivative must be the same"):
            levin.levin_integrate_bessel_single(*args, result, None, changed)
    levin.levin_integrate_bessel_single(*args, result, None, np.array([0, 1, 2]))
    double = pylevin.pylevin(2, x, integrand(x)[:, None], False, False, 1)
    for wrong in (np.ones(M, int), np.ones((M, 3), int)):
        with pytest.raises(ValueError, match=r"shape \(M, 2\)"):
            double.levin_integrate_bessel_double(args[0], args[1], args[2], args[2], args[3], args[3], result, None, wrong)
