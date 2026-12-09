"""Spherical Bessel functions for 2 <= ell <= 406 at large arguments (pylevin::sph_bessel_upward).

gsl_sf_bessel_jl takes a continued-fraction branch there (it switches to Olver's asymptotics only above ell = 406),
which is slow at large z and inaccurate for 120 <~ ell <= 406: single-Bessel integrals were off by up to 5e-5, and
double-Bessel integrals with k_1 ~ k_2 by orders of magnitude. pylevin now uses upward recurrence for z > ell + 1;
Boost (super_accurate) is the independent reference.
"""

import warnings

import numpy as np
import pylevin as levin
import pytest


def single(ell, super_accurate):
    x = np.linspace(150.0, 7100.0, 2000)
    f = np.stack([np.exp(-((x - 3000.0) / 1500.0) ** 2), 1 + x / 7000.0], axis=1)
    k = np.geomspace(1e-3, 70.0, 120)                    # k x up to ~5e5
    lp = levin.pylevin(0, x, f, False, False, 4)
    lp.set_levin(8, 32, 1e-8, super_accurate, False)
    result = np.zeros((len(k), 2))
    lp.levin_integrate_bessel_single(np.full(len(k), 200.0), np.full(len(k), 7000.0), k, np.full(len(k), ell), result)
    return result


def double(ell, super_accurate):
    k = np.geomspace(1e-4, 100.0, 3000)
    f = (k ** 3 / (1 + (k / 0.02) ** 2.6))[:, None]
    chi_1 = np.array([1200.0, 1200.0, 1200.0, 5000.0])
    chi_2 = np.array([1200.0, 1200.05, 1201.0, 5000.5])   # k_1 = k_2 and k_1 ~ k_2
    lp = levin.pylevin(2, k, f, True, True, 4)
    lp.set_levin(8, 32, 1e-7, super_accurate, False)
    result = np.zeros((len(chi_1), 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lp.levin_integrate_bessel_double(np.full(len(chi_1), k[0]), np.full(len(chi_1), k[-1]), chi_1, chi_2,
                                         np.full(len(chi_1), ell), np.full(len(chi_1), ell), result)
    return result[:, 0]


@pytest.mark.parametrize("ell", [2, 150, 300, 406])
def test_single_bessel_large_argument(ell):
    default, boost = single(ell, False), single(ell, True)
    assert np.max(np.abs(default - boost)) < 1e-9 * np.max(np.abs(boost))


@pytest.mark.parametrize("ell", [192, 300])
def test_double_bessel_equal_arguments(ell):
    default, boost = double(ell, False), double(ell, True)
    assert np.max(np.abs(default - boost) / np.abs(boost)) < 1e-6
