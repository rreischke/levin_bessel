#include <vector>
#include <iostream>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "pylevin.h"
#include <gsl/gsl_errno.h>

namespace py = pybind11;
using namespace pybind11::literals;

namespace
{
py::array_t<double> as_result(const py::object &result)
{
     if (!py::isinstance<py::array_t<double>>(result))
     {
          throw py::type_error("result must be a numpy array of dtype float64, got " + (py::hasattr(result, "dtype") ? py::str(result.attr("dtype")) : py::str(result.get_type())).cast<std::string>());
     }
     return py::reinterpret_borrow<py::array_t<double>>(result);
}

void warn_unconverged(const pylevin &levin)
{
     const uint unconverged = levin.get_unconverged_integrals();
     if (!levin.is_verbose() || unconverged == 0)
     {
          return;
     }
     const std::string message = std::to_string(unconverged) + (unconverged == 1 ? " integral" : " integrals") +
                                 " did not reach the requested accuracy before the maximum number of bisections. Increase"
                                 " maximum_number_bisections_in or n_col_in in set_levin, or set tol_abs_in if they are close"
                                 " to zero (it applies to every integral alike).";
     if (PyErr_WarnEx(PyExc_RuntimeWarning, message.c_str(), 1) < 0)
     {
          throw py::error_already_set();
     }
}
}

PYBIND11_MODULE(pylevin, m)
{
     m.doc() = "Integrals over products of up to three spherical or cylindrical Bessel functions with Levin's method.";
     gsl_set_error_handler_off();

     py::class_<pylevin>(m, "pylevin", R"mydelimiter(
    Integrals over products of up to three Bessel functions with Levin's method.

    Create one instance per type of integral and set of integrands, optionally
    change the settings with set_levin, and integrate with
    levin_integrate_bessel_single, _double or _triple (matching the type). The
    first call determines the subintervals and stores every integral as a
    quadrature rule; update_integrand then replaces the integrands, and later
    calls only evaluate the stored rules.
)mydelimiter")
         .def(py::init([](uint type, const pylevin::array_double &x, const pylevin::array_double &integrand, bool logx, bool logy,
                          const std::optional<int> &nthread, bool diagonal)
                       {
                            const int threads = nthread.value_or(omp_get_max_threads());
                            if (threads < 1)
                            {
                                 throw py::value_error("nthread must be at least 1");
                            }
                            return std::make_unique<pylevin>(type, x, integrand, logx, logy, static_cast<uint>(threads), diagonal);
                       }),
              "type"_a, "x"_a, "integrand"_a, py::arg("logx") = false, py::arg("logy") = false, py::arg("nthread") = py::none(),
              py::arg("diagonal") = false, R"mydelimiter(
    Sets up the integrator for one type of integral and N integrands.

    Parameters
    ----------
    type : int
        0: single, 2: double, 4: triple spherical Bessel functions;
        1, 3, 5: the same for cylindrical Bessel functions (otherwise
        ValueError). The type cannot be changed later.
    x : 1d array
        Support of the integrands, finite and strictly increasing, at least 5
        points. The
        integration bounds should lie within it; outside of it the integrands
        are zero.
    integrand : 2d array, shape (len(x), N)
        The N integrands f_j(x), interpolated with a not-a-knot cubic spline
        (as scipy.interpolate.CubicSpline). For a single integrand, pass
        f[:, None].
    logx : bool, optional
        Interpolate in log x instead of x (x must then be positive). Default
        False.
    logy : bool, optional
        Interpolate log f instead of f, for every integrand that is positive
        everywhere (the others are interpolated linearly). Repeated calls are
        fastest with logy = False: with logy = True they evaluate exp of the
        spline at every node, up to about 5 times slower. Default False.
    nthread : int, optional
        Number of OpenMP threads, used over the integrals and over the
        integrands in update_integrand. Default None: omp_get_max_threads(),
        i.e. OMP_NUM_THREADS if set, otherwise all cores.
    diagonal : bool, optional
        If True, variable i only uses integrand i (or integrand[i], see the
        integration calls) and result has shape (M,); otherwise every
        variable uses every integrand and result has shape (M, N). Default
        False.
)mydelimiter")
         .def("set_levin",
              [](pylevin &self, uint n_col_in, uint maximum_number_bisections_in, double relative_accuracy_in, bool super_accurate,
                 bool verbose, double tol_abs_in, double max_ratio, double non_oscillatory, bool store_first_call)
              {
                   self.set_levin(n_col_in, maximum_number_bisections_in, relative_accuracy_in, super_accurate, verbose, tol_abs_in,
                                  max_ratio, non_oscillatory, store_first_call);
              },
              py::arg("n_col_in") = 8, py::arg("maximum_number_bisections_in") = 32, py::arg("relative_accuracy_in") = 1e-3,
              py::arg("super_accurate") = false, py::arg("verbose") = false,
              py::arg("tol_abs_in") = 0.0,
              py::arg("max_ratio") = 5.0,
              py::arg("non_oscillatory") = 0.5,
              py::arg("store_first_call") = true,
              py::call_guard<py::gil_scoped_release>(), R"mydelimiter(
    Sets the parameters of the integration. Without a call, the constructor
    uses the defaults, set_levin(8, 32, 1e-3, False, False). Calling set_levin again
    discards the subintervals and the stored rules, so that the next call
    starts afresh with the new settings.

    Parameters
    ----------
    n_col_in : int
        Number of collocation points per subinterval, at least 4, rounded up
        to an even number. The error of a subinterval is estimated from the result with
        half of them.
    maximum_number_bisections_in : int
        Maximum number of bisections per integral. Integrals that reach it
        before the requested accuracy are reported with verbose (see there). Bisections are only spent
        where they are needed, so raising it costs nothing for the integrals
        that converge.
    relative_accuracy_in : float
        Relative target accuracy: an integral I has converged once its
        estimated error is below max(relative_accuracy_in abs(I), tol_abs_in). The
        error estimate of a subinterval includes the part of the integrand
        the collocation points do not resolve (the last Chebyshev
        coefficients of its interpolant times the integral of the Bessel
        envelope), so that features such as BAO wiggles are refined. As for
        any adaptive error estimate, choose it somewhat below the accuracy you
        need.
    super_accurate : bool
        Bessel functions from boost (True) instead of the default (False):
        spherical orders 2 to 406 at arguments z > ell + 1 by upward
        recurrence (fast and accurate there, where gsl is slow and, for
        ell >~ 120, inaccurate), everything else from gsl. boost is about as
        fast below ell = 407 and ~30x slower above. Importing pylevin turns gsl's error
        handler off (for every module in the process), which would abort
        where the Bessel functions underflow to zero.
    verbose : bool
        Print every integral that does not converge to stderr, and raise one
        RuntimeWarning per integration call with their number. Without it,
        unconverged integrals are not reported.
    tol_abs_in : float, optional
        Absolute target accuracy in the units of the integrals, see
        relative_accuracy_in. It applies to every integral alike: it helps
        integrals close to zero converge if all integrals are of similar size,
        but otherwise costs the small ones their accuracy. Default 0.
    max_ratio : float, optional
        Caps b / max(a, x_t) of every subinterval [a, b], with
        x_t = min_i (ell_i + 1) / k_i roughly where the Bessel functions start
        to oscillate. Without it, the error estimate can report convergence on
        subintervals spanning many decades in x while the result is off by up
        to ~1e-2. Wide intervals are split into such pieces from the start;
        the pieces count towards the maximum number of bisections. 0 disables
        it. Default 5.
    non_oscillatory : float, optional
        Pieces with (k_1 + k_2 + ...)(b - a) below this value use
        interpolatory quadrature on the collocation nodes instead of Levin's
        method, whose collocation matrix is nearly singular there (results
        good to ~1e-4, or off by O(1) for ell = 0 at small k). 0 disables it;
        together with max_ratio = 0 this reproduces the behaviour before both
        safeguards. Independently of it, a piece starting at x = 0 always uses
        this quadrature. Default 0.5.
    store_first_call : bool, optional
        Store every integral as a quadrature rule (see get_quadrature) already
        in the first call, while determining the subintervals, so that every
        later call only evaluates the rules. This makes the first call
        slightly slower, and already the second call is fast. False stores the
        rules in the second call instead, which solves the final subintervals
        again, so that only the third call is fast. Default True.
)mydelimiter")
         .def("get_integrand", &pylevin::get_integrand,
              "x"_a, R"mydelimiter(
    Evaluates the interpolated integrands.

    Parameters
    ----------
    x : 1d array
        Points at which the integrands are evaluated; they are zero outside
        the support passed to the constructor or update_integrand.

    Returns
    -------
    2d array, shape (len(x), N)
)mydelimiter")
         .def("get_quadrature", &pylevin::get_quadrature, R"mydelimiter(
    Returns the stored integrals as quadrature rules, I_p = sum_n w_n f(x_n).

    The rules do not depend on the integrand and hold as long as x_min, x_max,
    k, ell and integrand of the integration call stay the same, so they only
    need to be exported once; update_integrand does not change them. They
    allow evaluating repeat calls elsewhere, e.g. with jax on a GPU, with the
    integrand evaluated directly at the nodes. Available after the first
    integration call (the second with store_first_call = False, see
    set_levin).

    Returns
    -------
    x : 1d array
        Nodes x_n of all integrals; pylevin itself sets the integrands to zero
        outside the support x passed to the constructor.
    weights : 1d array
        Weights w_n, same shape as x.
    offsets : 1d int array
        The nodes of integral p are x[offsets[p]:offsets[p + 1]]. In diagonal
        mode p is the variable i of result[i]; otherwise result[i, j]
        (variable i, integrand j) is p = j * M + i.
)mydelimiter")
         .def("update_integrand", &pylevin::update_integrand,
              "x"_a, "integrand"_a, "logx"_a, "logy"_a,
              py::call_guard<py::gil_scoped_release>(), R"mydelimiter(
    Replaces the integrands, keeping the subintervals and the stored rules.

    Only use it if the oscillatory part of the integrals stays the same: the
    integration bounds, k, ell and the integrand map must not change, otherwise
    create a new instance. The subintervals were chosen for the first
    integrands, so new integrands should be similar to them, as usually in
    inference. Repeat calls are fastest with logy = False and an unchanged x
    (with logy = True, exp of the spline at every node, up to about 5 times
    slower).
    A new x may have any length; the first call with it is slower, the
    following ones are fast again.

    Parameters
    ----------
    x : 1d array
        Support of the integrands, as in the constructor.
    integrand : 2d array, shape (len(x), N)
        The new integrands, with the same N as in the constructor.
    logx, logy : bool
        As in the constructor.
)mydelimiter")
         .def("levin_integrate_bessel_single",
              [](pylevin &self, const pylevin::array_double &x_min, const pylevin::array_double &x_max, const pylevin::array_double &k,
                 const pylevin::array_int &ell, const py::object &result_in, const std::optional<pylevin::array_int> &integrand,
                 const std::optional<pylevin::array_int> &derivative)
              {
                   {
                        py::array_t<double> result = as_result(result_in);
                        py::gil_scoped_release release;
                        self.levin_integrate_bessel_single(x_min, x_max, k, ell, result, integrand, derivative);
                   }
                   warn_unconverged(self);
              },
              "x_min"_a, "x_max"_a, "k"_a, "ell"_a, "result"_a, py::arg("integrand") = py::none(), py::arg("derivative") = py::none(), R"mydelimiter(
    Integrates int_a^b j_ell(k x) f_j(x) dx for type 0 or 1.

    .. math::

        I_{ij} = \int_{a_i}^{b_i} j_{\ell_i}(k_i x)\, f_j(x)\, \mathrm{d}x

    for the variables i (x_min[i] = a_i, x_max[i] = b_i, ...) and the integrands
    j, with spherical (even types) or cylindrical (odd types) Bessel functions.

    Parameters
    ----------
    x_min, x_max : 1d arrays, shape (M,)
        Integration bounds, with x_min <= x_max (otherwise ValueError).
    k : 1d array, shape (M,)
        Wavenumbers of the Bessel function.
    ell : 1d int array
        Orders of the Bessel functions, non-negative integers, shape (M,).
    result : float64 array
        Filled in place: shape (M, N), or (M,) in diagonal mode (otherwise
        ValueError; another dtype raises TypeError). M must stay the same in
        later calls, whose rules belong to the first one.
    integrand : 1d int array, optional
        Only in diagonal mode: result[i] integrates integrand integrand[i],
        so that many variables can share an integrand (e.g. all multipoles of
        integrands depending on k only). Default: variable i uses integrand i
        (then M = N). Like k and ell it must not change between calls.
    derivative : 1d int array, shape (M,), optional
        Order d (0, 1 or 2) of the derivative of the Bessel function with
        respect to its argument, per variable: variable i integrates
        j_ell^(d)(k x) f_j(x), e.g. j_ell''(k chi) for redshift-space
        distortions. Default: no derivatives. Like k and ell it must not
        change between calls.

    Notes
    -----
    x_min, x_max and k must be finite, and for spherical Bessel functions
    (types 0, 2, 4) non-negative (otherwise ValueError); cylindrical ones also
    allow negative x. Derivatives use j^(d) = r_0 j_ell + r_1 j_(ell+1), the
    recursion of the Levin ODE, so they cost no extra Bessel functions; the
    smooth path (x_min = 0 or k (x_max - x_min) < non_oscillatory) uses the
    regular forms in j_(ell-2) ... j_(ell+2). The first call determines the subintervals and stores every integral
    as a quadrature rule, later calls only evaluate the rules for the current
    integrands (see set_levin and update_integrand). With verbose (set_levin),
    integrals that reach the maximum number of bisections before the
    requested accuracy give one RuntimeWarning per call.
)mydelimiter")
         .def("levin_integrate_bessel_double",
              [](pylevin &self, const pylevin::array_double &x_min, const pylevin::array_double &x_max, const pylevin::array_double &k_1,
                 const pylevin::array_double &k_2, const pylevin::array_int &ell_1, const pylevin::array_int &ell_2, const py::object &result_in,
                 const std::optional<pylevin::array_int> &integrand,
                 const std::optional<pylevin::array_int> &derivative)
              {
                   {
                        py::array_t<double> result = as_result(result_in);
                        py::gil_scoped_release release;
                        self.levin_integrate_bessel_double(x_min, x_max, k_1, k_2, ell_1, ell_2, result, integrand, derivative);
                   }
                   warn_unconverged(self);
              },
              "x_min"_a, "x_max"_a, "k_1"_a, "k_2"_a, "ell_1"_a, "ell_2"_a, "result"_a, py::arg("integrand") = py::none(), py::arg("derivative") = py::none(), R"mydelimiter(
    Integrates int_a^b j_ell_1(k_1 x) j_ell_2(k_2 x) f_j(x) dx for type 2 or 3.

    .. math::

        I_{ij} = \int_{a_i}^{b_i} j_{\ell_{1,i}}(k_{1,i} x)\, j_{\ell_{2,i}}(k_{2,i} x)\, f_j(x)\, \mathrm{d}x

    for the variables i (x_min[i] = a_i, x_max[i] = b_i, ...) and the integrands
    j, with spherical (even types) or cylindrical (odd types) Bessel functions.

    Parameters
    ----------
    x_min, x_max : 1d arrays, shape (M,)
        Integration bounds, with x_min <= x_max (otherwise ValueError).
    k_1, k_2 : 1d arrays, shape (M,)
        Wavenumbers of the two Bessel functions.
    ell_1, ell_2 : 1d int arrays
        Orders of the Bessel functions, non-negative integers, shape (M,).
    result : float64 array
        Filled in place: shape (M, N), or (M,) in diagonal mode (otherwise
        ValueError; another dtype raises TypeError). M must stay the same in
        later calls, whose rules belong to the first one.
    integrand : 1d int array, optional
        Only in diagonal mode: result[i] integrates integrand integrand[i],
        so that many variables can share an integrand (e.g. all multipoles of
        integrands depending on k only). Default: variable i uses integrand i
        (then M = N). Like k and ell it must not change between calls.
    derivative : 2d int array, shape (M, 2), optional
        Orders (0, 1 or 2) of the derivatives of the 2 Bessel functions
        with respect to their arguments, column n for the n-th function:
        [2, 0] integrates j_ell_1''(k_1 x) j_ell_2(k_2 x) f_j(x).
        Default: no derivatives. Like k and ell it must not change between
        calls.

    Notes
    -----
    x_min, x_max and k must be finite, and for spherical Bessel functions
    (types 0, 2, 4) non-negative (otherwise ValueError); cylindrical ones also
    allow negative x. Derivatives use j^(d) = r_0 j_ell + r_1 j_(ell+1), the
    recursion of the Levin ODE, so they cost no extra Bessel functions; the
    smooth path (x_min = 0 or k (x_max - x_min) < non_oscillatory) uses the
    regular forms in j_(ell-2) ... j_(ell+2). The first call determines the subintervals and stores every integral
    as a quadrature rule, later calls only evaluate the rules for the current
    integrands (see set_levin and update_integrand). With verbose (set_levin),
    integrals that reach the maximum number of bisections before the
    requested accuracy give one RuntimeWarning per call.
)mydelimiter")
         .def("levin_integrate_bessel_triple",
              [](pylevin &self, const pylevin::array_double &x_min, const pylevin::array_double &x_max, const pylevin::array_double &k_1,
                 const pylevin::array_double &k_2, const pylevin::array_double &k_3, const pylevin::array_int &ell_1, const pylevin::array_int &ell_2,
                 const pylevin::array_int &ell_3, const py::object &result_in, const std::optional<pylevin::array_int> &integrand,
                 const std::optional<pylevin::array_int> &derivative)
              {
                   {
                        py::array_t<double> result = as_result(result_in);
                        py::gil_scoped_release release;
                        self.levin_integrate_bessel_triple(x_min, x_max, k_1, k_2, k_3, ell_1, ell_2, ell_3, result, integrand, derivative);
                   }
                   warn_unconverged(self);
              },
              "x_min"_a, "x_max"_a, "k_1"_a, "k_2"_a, "k_3"_a, "ell_1"_a, "ell_2"_a, "ell_3"_a, "result"_a, py::arg("integrand") = py::none(), py::arg("derivative") = py::none(), R"mydelimiter(
    Integrates int_a^b j_ell_1(k_1 x) j_ell_2(k_2 x) j_ell_3(k_3 x) f_j(x) dx for type 4 or 5.

    .. math::

        I_{ij} = \int_{a_i}^{b_i} j_{\ell_{1,i}}(k_{1,i} x)\, j_{\ell_{2,i}}(k_{2,i} x)\, j_{\ell_{3,i}}(k_{3,i} x)\, f_j(x)\, \mathrm{d}x

    for the variables i (x_min[i] = a_i, x_max[i] = b_i, ...) and the integrands
    j, with spherical (even types) or cylindrical (odd types) Bessel functions.

    Parameters
    ----------
    x_min, x_max : 1d arrays, shape (M,)
        Integration bounds, with x_min <= x_max (otherwise ValueError).
    k_1, k_2, k_3 : 1d arrays, shape (M,)
        Wavenumbers of the three Bessel functions.
    ell_1, ell_2, ell_3 : 1d int arrays
        Orders of the Bessel functions, non-negative integers, shape (M,).
    result : float64 array
        Filled in place: shape (M, N), or (M,) in diagonal mode (otherwise
        ValueError; another dtype raises TypeError). M must stay the same in
        later calls, whose rules belong to the first one.
    integrand : 1d int array, optional
        Only in diagonal mode: result[i] integrates integrand integrand[i],
        so that many variables can share an integrand (e.g. all multipoles of
        integrands depending on k only). Default: variable i uses integrand i
        (then M = N). Like k and ell it must not change between calls.
    derivative : 2d int array, shape (M, 3), optional
        Orders (0, 1 or 2) of the derivatives of the 3 Bessel functions
        with respect to their arguments, column n for the n-th function:
        [2, 0, 0] integrates j_ell_1''(k_1 x) j_ell_2(k_2 x) j_ell_3(k_3 x) f_j(x).
        Default: no derivatives. Like k and ell it must not change between
        calls.

    Notes
    -----
    x_min, x_max and k must be finite, and for spherical Bessel functions
    (types 0, 2, 4) non-negative (otherwise ValueError); cylindrical ones also
    allow negative x. Derivatives use j^(d) = r_0 j_ell + r_1 j_(ell+1), the
    recursion of the Levin ODE, so they cost no extra Bessel functions; the
    smooth path (x_min = 0 or k (x_max - x_min) < non_oscillatory) uses the
    regular forms in j_(ell-2) ... j_(ell+2). The first call determines the subintervals and stores every integral
    as a quadrature rule, later calls only evaluate the rules for the current
    integrands (see set_levin and update_integrand). With verbose (set_levin),
    integrals that reach the maximum number of bisections before the
    requested accuracy give one RuntimeWarning per call.
)mydelimiter");
}
