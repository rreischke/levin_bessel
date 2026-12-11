Running the code
================

This page summarises how to use ``levin``; all methods are described in the :doc:`../api`. The notebooks in the ``tutorial`` directory contain the full examples, with comparisons to other methods and plots:

* `levin_tutorial.ipynb <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_tutorial.ipynb>`_: integrals over one, two and three Bessel functions and their derivatives, updating the integrand, diagonal mode and shared integrands, exporting the quadrature rules, and integrating many integrand sets at once.
* `levin_cosmology_tutorial.ipynb <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_cosmology_tutorial.ipynb>`_: repeated integrals across cosmologies, compared with new instances, ``hankl`` and the direct integral.
* `levin_colab_gpu.ipynb <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_colab_gpu.ipynb>`_ (`open in Colab <https://colab.research.google.com/github/rreischke/levin_bessel/blob/main/tutorial/levin_colab_gpu.ipynb>`__): ``jax`` on a GPU, the comparisons to ``hankl`` and ``CCL`` from the paper, and the angular power spectra of many narrow top-hat shells across cosmologies.
* `levin_colab_cosmology_chain.ipynb <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_colab_cosmology_chain.ipynb>`_ (`open in Colab <https://colab.research.google.com/github/rreischke/levin_bessel/blob/main/tutorial/levin_colab_cosmology_chain.ipynb>`__): the cosmology tutorial on a GPU, with the power spectrum in ``jax``, the comparison to ``hankl``, batches of cosmologies, and an ``emcee`` chain with all walkers evaluated together on the GPU, compared with a Fisher matrix from ``jax.jacfwd``.
* `levin_cosmic_shear_chain.ipynb <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_cosmic_shear_chain.ipynb>`_: an MCMC for tomographic cosmic shear with non-Limber spectra, compared with ``CCL``; with ``update_integrand`` on the CPU and entirely in ``jax`` (``cosmopower-jax`` emulators, exported rules, ``emcee`` and a Fisher matrix from exact derivatives).
* `levin_galaxy_clustering_chain.ipynb <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_galaxy_clustering_chain.ipynb>`_: the same for tomographic galaxy clustering, with non-Limber spectra at all multipoles, compared with ``CCL`` and with the Limber approximation, whose shift of the parameters the chains and the Fisher matrix quantify.
* `levin_double_bessel_covariance.ipynb <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_double_bessel_covariance.ipynb>`_: products of two Bessel functions, the Gaussian covariances of the redshift-space correlation function multipoles (spherical) and of the cosmic shear correlation functions :math:`\xi_\pm` (cylindrical, including :math:`J_0 J_4`), with ``update_integrand`` for other surveys.
* `levin_triple_bessel_3pcf.ipynb <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_triple_bessel_3pcf.ipynb>`_: products of three Bessel functions, a closed-form triangle integral and the Gaussian covariance of the three-point correlation function multipoles, checked with Gaussian random fields.


A first integral
----------------

``levin`` calculates integrals of the type

.. math::

    I_{ij} = \int_{a_i}^{b_i} f_j(x)\, j_{\ell_i}(k_i x)\, \mathrm{d}x\,,

for ``N`` integrands :math:`f_j(x)` and ``M`` variables :math:`(a_i, b_i, k_i, \ell_i)`, where :math:`j_\ell` is a spherical or cylindrical Bessel function, or a product of two or three of them.

.. code-block:: python

    import numpy as np
    import pylevin as levin

    x = np.geomspace(1e-3, 100, 200)                # support of the integrands
    f = np.stack([x**2*np.exp(-0.05*x**2),
                  x*np.exp(-0.1*x)], axis = 1)      # shape (len(x), N)

    lp = levin.pylevin(0, x, f, True, True, 4)      # type 0: one spherical Bessel function, 4 threads
    lp.set_levin(16, 32, 1e-6, True, False)         # collocation points, maximum bisections, accuracy, boost, verbose

    k = np.geomspace(1e-2, 10, 100)
    ell = np.full(k.size, 2)
    result = np.zeros((k.size, f.shape[1]))         # shape (M, N)
    lp.levin_integrate_bessel_single(np.full(k.size, x[0]), np.full(k.size, x[-1]), k, ell, result)

``result[i, j]`` is the integral over integrand ``j`` for variable ``i``. Products of Bessel functions use the types ``2`` to ``5`` with ``levin_integrate_bessel_double`` and ``levin_integrate_bessel_triple``, which take one ``k`` and ``ell`` array per Bessel function.

The integrands are interpolated with a not-a-knot cubic spline (as ``scipy.interpolate.CubicSpline``), in :math:`\log x` if ``logx = True`` and of :math:`\log f` if ``logy = True``. ``logy`` is applied to each integrand that is positive everywhere; the others are interpolated linearly. Outside of ``x`` the integrands are zero, and ``x`` must be strictly increasing with at least 5 points. ``get_integrand(x)`` returns the interpolated integrands.


Repeated integrals
------------------

An instance remembers the integrals it has calculated, so that calling it again with the same variables is much faster:

1. The first call determines the subintervals (the bisection) for each integral and stores each integral as a quadrature rule, :math:`I = \sum_n w_n f(x_n)`, with weights that do not depend on :math:`f`.
2. Every later call only evaluates these rules for the current integrands.

Storing the rules makes the first call slightly slower, and already the second call is fast. With ``store_first_call = False`` in ``set_levin``, the first call only determines the subintervals and the second call stores the rules, solving the final subintervals again, so that only the third call is fast; this only pays off if every integral is needed once.

New integrands are passed with ``update_integrand``. The integration boundaries, ``k`` and ``ell`` must stay the same; otherwise create a new instance. A call with a different number of integrals raises a ``ValueError``. The subintervals were chosen for the first integrands, so new integrands should be similar to them, as is usually the case in inference.

.. code-block:: python

    x_min, x_max = np.full(k.size, x[0]), np.full(k.size, x[-1])
    lp.levin_integrate_bessel_single(x_min, x_max, k, ell, result)  # bisection, storing the quadrature rules

    for amplitude in np.linspace(0.5, 1.5, 100):
        lp.update_integrand(x, amplitude*f, True, True)
        lp.levin_integrate_bessel_single(x_min, x_max, k, ell, result)

The `cosmology tutorial <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_cosmology_tutorial.ipynb>`_ shows that this is accurate for correlation function multipoles across a range of cosmologies: the updated instance agrees with the direct integral as well as a new instance does, at a hundredth of the cost.

Repeated calls are fastest with ``logy = False`` and an unchanged ``x``: the integrals are then weighted sums of the new samples, without computing the spline. With ``logy = True`` every repeat call evaluates the exponential of the spline at every node, up to about 5 times slower, so use it only where a linear spline of the samples is not accurate enough (e.g. integrands over many orders of magnitude on a coarse grid). ``update_integrand`` also accepts a new ``x``, of any length; the first update with a new ``x`` takes about as long as a call on the old one, the following ones are fast again. ``set_levin`` discards the subintervals and the stored integrals, so that the next call starts afresh with the new settings.


Diagonal mode and shared integrands
-----------------------------------

With ``diagonal = True`` in the constructor, variable ``i`` only uses integrand ``i`` and ``result`` has shape ``(M)``, with ``M = N``. Often the same integrands are needed for several Bessel orders, for example when :math:`f_j` depends on :math:`k_j` only but the integral is required for many multipoles. The ``integrand`` argument then tells a single instance which integrand each variable uses, so that the integrands are stored and updated only once:

.. code-block:: python

    lp = levin.pylevin(0, x, f_of_k, True, False, 4, True)   # one integrand per k
    lp.set_levin(16, 32, 1e-6, True, False)

    ells = np.arange(2, 100)
    k_all = np.tile(k, len(ells))
    ell_all = np.repeat(ells, len(k))
    integrand_all = np.tile(np.arange(len(k)), len(ells))    # variable i uses integrand integrand_all[i]
    result = np.zeros(len(k_all))
    lp.levin_integrate_bessel_single(np.full(len(k_all), x[0]), np.full(len(k_all), x[-1]),
                                     k_all, ell_all, result, integrand = integrand_all)
    result = result.reshape(len(ells), len(k))

Like ``k`` and ``ell``, the indices must not change between calls.


Derivatives of Bessel functions
-------------------------------

The optional ``derivative`` argument replaces a Bessel function by its first or second derivative with respect to its argument, :math:`j^{(d)}_\ell(kx)` with :math:`d = 0, 1, 2`. It takes one order per variable, shape ``(M)``, and for products of Bessel functions one per variable and Bessel function, shape ``(M, 2)`` or ``(M, 3)``. For example, the redshift-space distortion kernel :math:`-\int f(\chi)\, n(\chi)\, j_\ell''(k\chi)\,\mathrm{d}\chi` is

.. code-block:: python

    lp.levin_integrate_bessel_single(chi_min, chi_max, k, ell, result, derivative = np.full(len(k), 2))
    result *= -1

The derivatives are linear combinations :math:`j^{(d)}_\ell = r_0(z) j_\ell(z) + r_1(z) j_{\ell+1}(z)` of the two functions the method already uses (e.g. :math:`j_\ell'' = (\ell(\ell-1)/z^2 - 1) j_\ell + 2 j_{\ell+1}/z`), so a derivative costs about as much as the Bessel function itself, against three integrals for the identity :math:`j_\ell'' = a j_{\ell-2} + b j_\ell + c j_{\ell+2}`. Orders can differ between variables, and ``0`` everywhere is the same as no ``derivative``. Like ``k`` and ``ell``, the orders must not change between calls; the stored rules (``get_quadrature``) include them.

Exporting the quadrature rules
------------------------------

After the first call, ``get_quadrature()`` returns the stored rules, so that repeated integrals can be evaluated elsewhere, for example with ``jax`` on a GPU, or with the integrands evaluated directly at the nodes instead of interpolated:

.. code-block:: python

    x_nodes, weights, offsets = lp.get_quadrature()
    n_integrals = len(offsets) - 1
    integral = np.repeat(np.arange(n_integrals), np.diff(offsets))   # integral of each node
    f_nodes = my_integrand(x_nodes, integrand_all[integral])         # any function of x and the integrand index
    result = np.bincount(integral, weights*f_nodes, minlength = n_integrals)

The nodes of integral ``p`` are ``x_nodes[offsets[p]:offsets[p + 1]]``; in diagonal mode ``p`` is the variable, otherwise ``result[i, j]`` is ``p = j*M + i``. With ``jax``, ``jax.ops.segment_sum(weights*f_nodes, integral, num_segments = n_integrals)`` does the same and is differentiable.

The rules do not depend on the integrands, so they only have to be exported once: ``update_integrand`` does not change them, and evaluating them for new integrands needs no call to ``levin`` at all.

For integrands given as samples on ``x`` with ``logy = False``, the spline is linear in the samples, so the rules and the spline combine into one matrix ``W``. In the example of the previous section, the integral for multipole ``ells[l]`` over integrand ``j`` is then ``W[j, l] @ f[:, j]``:

.. code-block:: python

    import scipy.sparse as sparse
    from scipy.interpolate import CubicSpline

    rule = sparse.csr_matrix((weights, np.arange(len(x_nodes)), offsets), shape = (n_integrals, len(x_nodes)))
    spline = CubicSpline(np.log(x), np.eye(len(x)))(np.log(x_nodes))   # spline at the nodes for unit samples (logx = True)
    W = np.asarray(rule @ spline).reshape(len(ells), len(k), len(x)).transpose(1, 0, 2).copy()

    f_new = ...                                                          # new samples on x, shape (len(x), len(k))
    result_new = (W @ f_new.T[:, :, None])[:, :, 0].T                    # shape (len(ells), len(k)), no update_integrand needed

For a single integrand set this is about as fast as ``update_integrand`` and a repeated call, since ``levin`` applies the same weights to the samples itself. It pays off for many integrand sets at once, for example in a sampler: with ``f_sets`` of shape ``(len(k), len(x), n_sets)``, ``W @ f_sets`` is one batched matrix product. The nodes must lie inside ``x`` (``levin`` sets the integrands to zero outside, the scipy spline extrapolates). The tutorial and the `cosmology tutorial <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_cosmology_tutorial.ipynb>`_ show full examples, and the `GPU notebook <https://github.com/rreischke/levin_bessel/blob/main/tutorial/levin_colab_gpu.ipynb>`_ runs them with ``jax`` on a GPU.


Accuracy and solvers
--------------------

``set_levin(n_col_in = 8, maximum_number_bisections_in = 32, relative_accuracy_in = 1e-3, super_accurate = False, verbose = False, tol_abs_in = 0.0, max_ratio = 5.0, non_oscillatory = 0.5, store_first_call = True)`` controls the integration; every argument can be given by keyword:

* ``n_col_in`` collocation points per subinterval, ``maximum_number_bisections_in`` and the relative (``relative_accuracy_in``) and absolute (``tol_abs_in``) target accuracy set the adaptive bisection. The error estimate of each subinterval includes the part of the integrand the collocation points do not resolve, so that features such as the BAO wiggles of a power spectrum are not missed. As for any adaptive error estimate, choose the accuracy somewhat below the one you need. With ``verbose = True``, integrals that reach ``maximum_bisections`` before the requested accuracy are listed and the call raises one ``RuntimeWarning`` with their number; without it they are not reported. Increase ``maximum_number_bisections_in`` or ``n_col_in`` then. Raising ``maximum_number_bisections_in`` costs nothing for the integrals that converge. This often concerns integrals close to zero, where the relative accuracy cannot be reached; ``tol_abs_in`` helps there only if all integrals are of similar size, since it applies to every integral alike.
* ``super_accurate = True`` uses ``boost`` for the Bessel functions. By default, spherical Bessel functions of order 2 to 406 at arguments :math:`z > \ell + 1` come from upward recurrence, and everything else from ``gsl``. ``gsl`` is slow in that range, and for :math:`\ell \gtrsim 120` inaccurate (up to :math:`5\times10^{-5}` in single-Bessel integrals, orders of magnitude in double-Bessel integrals with :math:`k_1 \approx k_2`). ``boost`` is about as fast below :math:`\ell = 407` and about 30 times slower above.
* ``store_first_call`` stores the quadrature rules in the first call (see `Repeated integrals`_); ``False`` stores them in the second.
* ``max_ratio`` and ``non_oscillatory`` guard against wrong results on subintervals spanning many decades in ``x`` and on subintervals where the Bessel functions barely oscillate; ``0`` disables them.

In non-diagonal mode, the integrands of one variable share the work that does not depend on them: their subintervals come from the same bisection tree, so the solution of the collocation system, the Bessel functions and the rule of a subinterval are computed once and reused by every integrand that reaches it: each subinterval solves the adjoint system once, after which the integral of every integrand is a dot product with its values at the nodes. The results are identical to integrating each integrand on its own, and several integrands per variable cost much less than separate instances (3 integrands about 1.7 times, 6 about 3 times the time of one, instead of 3 and 6). This applies when there are at least as many variables as integrands, the usual case.

``nthread`` in the constructor sets the number of OpenMP threads, which are used over the integrals and over the integrands in ``update_integrand``; by default it is ``omp_get_max_threads()`` (``OMP_NUM_THREADS`` if set, otherwise all cores). ``logx`` and ``logy`` default to ``False``, and every argument of ``set_levin`` has a default, so ``lp.set_levin(relative_accuracy_in=1e-5)`` changes only the accuracy.
