"""In non-diagonal mode the integrands of a variable share the LU decompositions, Bessel functions and rules of
their common subintervals. Each integrand still bisects on its own, so the results and the stored rules must be
bit-identical to integrating every integrand in an instance of its own (repeat calls to a few ulp, as before
the sharing)."""

import numpy as np
import pylevin
import pytest

x = np.geomspace(1e-2, 150, 1500)
N = 4
f = np.stack([x**2 * np.exp(-0.01 * (1 + 0.5 * j) * x**2) * (1 + 0.3 * np.sin(0.3 * x + j)) + 1e-3 for j in range(N)], 1)


def call(levin, integral_type, result, derivative):
    rng = np.random.default_rng(0)
    M = 30
    bounds = (np.where(np.arange(M) % 3 == 0, 0.0, 0.5), np.full(M, 120.0))
    k = [np.geomspace(0.05, 20, M), rng.permutation(np.geomspace(0.07, 10, M)), np.geomspace(0.1, 4, M)[::-1]]
    ell = [rng.integers(0, 300 if integral_type < 2 else 40, M) for _ in range(3)]
    count = 1 + integral_type // 2
    orders = None
    if derivative:
        orders = rng.integers(0, 3, M) if count == 1 else rng.integers(0, 3, (M, count))
    if count == 1:
        levin.levin_integrate_bessel_single(*bounds, k[0], ell[0], result, None, orders)
    elif count == 2:
        levin.levin_integrate_bessel_double(*bounds, k[0], k[1], ell[0], ell[1], result, None, orders)
    else:
        levin.levin_integrate_bessel_triple(*bounds, k[0] / 3, k[1] / 2, k[2], ell[0], ell[1], ell[2], result, None, orders)


@pytest.mark.parametrize("derivative", [False, True])
@pytest.mark.parametrize("store_first_call", [True, False])
@pytest.mark.parametrize("integral_type", [0, 1, 2, 4])
def test_shared_pieces_are_bit_identical(integral_type, store_first_call, derivative):
    def run(integrands):
        levin = pylevin.pylevin(integral_type, x, integrands, False, False, 2)
        levin.set_levin(8, 32, 1e-6, False, False, store_first_call=store_first_call)
        results = []
        for _ in range(3):
            result = np.zeros((30, integrands.shape[1]))
            call(levin, integral_type, result, derivative)
            results.append(result)
        return results, levin.get_quadrature()

    together, (x_nodes, weights, offsets) = run(f)
    for j in range(N):
        alone, (x_alone, weights_alone, offsets_alone) = run(f[:, j:j + 1])
        np.testing.assert_array_equal(together[0][:, j], alone[0][:, 0])
        # repeat calls fold the rules with the spline, summed in an order that depends on N (a few ulp)
        for result, result_alone in zip(together[1:], alone[1:]):
            np.testing.assert_allclose(result[:, j], result_alone[:, 0], rtol=0, atol=1e-14 * np.abs(result_alone).max())
        # rule of result[i, j] is p = j*M + i
        nodes = slice(offsets[j * 30], offsets[(j + 1) * 30])
        np.testing.assert_array_equal(weights[nodes], weights_alone)
        np.testing.assert_array_equal(x_nodes[nodes], x_alone)
