#include "pylevin.h"
#include <boost/math/special_functions/bessel.hpp>
#include <array>
#include <cstring>
#include <iterator>
#include <limits>

namespace
{
    // the OpenMP thread of the integral being computed, set once per integral (omp_get_thread_num is slow on macOS)
    thread_local uint current_thread = 0;

    // log and exp behind calls the optimiser cannot hoist out of their branches (see inhomogeneity)
    [[gnu::noinline]] double log_not_speculated(double x)
    {
        return std::log(x);
    }

    [[gnu::noinline]] double exp_not_speculated(double x)
    {
        return std::exp(x);
    }

    bool is_finite(double value)
    {
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof bits);
        const volatile std::uint64_t opaque = bits;
        return ((opaque >> 52) & 0x7ff) != 0x7ff;
    }

    void fill_chebyshev_basis(double x, uint col, double *values, double *derivatives)
    {
        if (col == 0)
        {
            return;
        }

        values[0] = 1.0;
        derivatives[0] = 0.0;
        if (col == 1)
        {
            return;
        }

        values[1] = x;
        derivatives[1] = 1.0;
        for (uint m = 2; m < col; ++m)
        {
            values[m] = 2.0 * x * values[m - 1] - values[m - 2];
            derivatives[m] = 2.0 * values[m - 1] + 2.0 * x * derivatives[m - 1] - derivatives[m - 2];
        }
    }

    bool dense_pivot_solve(std::vector<double> &matrix, uint size, std::vector<double> &rhs)
    {
        if (matrix.size() != size * size || rhs.size() != size)
        {
            return false;
        }
        double matrix_scale = 0.0;
        for (double value : matrix)
        {
            matrix_scale = std::max(matrix_scale, std::abs(value));
        }
        const double pivot_floor = 32.0 * std::numeric_limits<double>::epsilon() * matrix_scale;
        for (uint column = 0; column < size; ++column)
        {
            uint pivot_row = column;
            double pivot_abs = std::abs(matrix[column * size + column]);
            for (uint row = column + 1; row < size; ++row)
            {
                const double candidate = std::abs(matrix[row * size + column]);
                if (candidate > pivot_abs)
                {
                    pivot_abs = candidate;
                    pivot_row = row;
                }
            }
            if (!is_finite(pivot_abs) || pivot_abs <= pivot_floor)
            {
                return false;
            }
            if (pivot_row != column)
            {
                for (uint j = column; j < size; ++j)
                {
                    std::swap(matrix[column * size + j], matrix[pivot_row * size + j]);
                }
                std::swap(rhs[column], rhs[pivot_row]);
            }
            for (uint row = column + 1; row < size; ++row)
            {
                const double multiplier = matrix[row * size + column] / matrix[column * size + column];
                matrix[row * size + column] = 0.0;
                for (uint j = column + 1; j < size; ++j)
                {
                    matrix[row * size + j] -= multiplier * matrix[column * size + j];
                }
                rhs[row] -= multiplier * rhs[column];
            }
        }
        for (int row = static_cast<int>(size) - 1; row >= 0; --row)
        {
            for (uint column = static_cast<uint>(row) + 1; column < size; ++column)
            {
                rhs[row] -= matrix[static_cast<uint>(row) * size + column] * rhs[column];
            }
            rhs[row] /= matrix[static_cast<uint>(row) * size + static_cast<uint>(row)];
            if (!is_finite(rhs[row]))
            {
                return false;
            }
        }
        return true;
    }

    std::vector<double> interpolatory_weights(uint col)
    {
        std::vector<double> matrix(static_cast<size_t>(col) * col);
        std::vector<double> moments(col, 0.0), values(col), derivatives(col);
        const double norm = -1.0 / cos(M_PI * ((1. + 2 * col) / (2 * col)));
        for (uint j = 0; j < col; j++)
        {
            const double y = norm * cos((2. * (j + 1) - 1) / (2. * col) * M_PI + M_PI);
            fill_chebyshev_basis(y, col, values.data(), derivatives.data());
            for (uint m = 0; m < col; m++)
            {
                matrix[m * col + j] = values[m];
            }
        }
        for (uint m = 0; m < col; m += 2)
        {
            moments[m] = 2.0 / (1.0 - static_cast<double>(m) * m);
        }
        if (!dense_pivot_solve(matrix, col, moments))
        {
            throw std::runtime_error("could not compute the interpolatory quadrature weights");
        }
        return moments;
    }

    template <uint N>
    bool lu_decompose_n(double *a, uint n_runtime, uint *permutation)
    {
        const uint n = N ? N : n_runtime;
        bool regular = true;
        for (uint i = 0; i < n; i++)
        {
            permutation[i] = i;
        }
        for (uint k = 0; k < n; k++)
        {
            uint pivot = k;
            double largest = std::abs(a[k * n + k]);
            for (uint i = k + 1; i < n; i++)
            {
                const double value = std::abs(a[i * n + k]);
                if (value > largest)
                {
                    largest = value;
                    pivot = i;
                }
            }
            if (!(largest > 0.0))
            {
                regular = false;
                continue;
            }
            if (pivot != k)
            {
                std::swap_ranges(a + k * n, a + (k + 1) * n, a + pivot * n);
                std::swap(permutation[k], permutation[pivot]);
            }
            const double *row_k = a + k * n;
            for (uint i = k + 1; i < n; i++)
            {
                double *row_i = a + i * n;
                const double factor = row_i[k] / row_k[k];
                row_i[k] = factor;
                if (factor == 0.0)
                {
                    continue;
                }
                for (uint j = k + 1; j < n; j++)
                {
                    row_i[j] -= factor * row_k[j];
                }
            }
        }
        return regular;
    }

    // solves a^T x = b 
    template <uint N>
    void lu_solve_transposed_n(const double *lu, uint n_runtime, const uint *permutation, bool regular, double *b, double *work)
    {
        const uint n = N ? N : n_runtime;
        if (!regular)
        {
            std::fill(b, b + n, std::numeric_limits<double>::quiet_NaN());
            return;
        }
        for (uint i = 0; i < n; i++)
        {
            const double *row = lu + i * n;
            b[i] /= row[i];
            for (uint j = i + 1; j < n; j++)
            {
                b[j] -= row[j] * b[i];
            }
        }
        for (uint i = n; i-- > 0;)
        {
            const double *row = lu + i * n;
            for (uint j = 0; j < i; j++)
            {
                b[j] -= row[j] * b[i];
            }
        }
        for (uint i = 0; i < n; i++)
        {
            work[permutation[i]] = b[i];
        }
        std::copy(work, work + n, b);
    }

#define PYLEVIN_LU_DISPATCH(function, n, ...) \
    switch (n)                                \
    {                                         \
    case 32:                                  \
        return function<32>(__VA_ARGS__);     \
    case 64:                                  \
        return function<64>(__VA_ARGS__);     \
    default:                                  \
        return function<0>(__VA_ARGS__);      \
    }

    bool lu_decompose(double *a, uint n, uint *permutation)
    {
        switch (n)
        {
        case 8:
            return lu_decompose_n<8>(a, n, permutation);
        case 16:
            return lu_decompose_n<16>(a, n, permutation);
        default:
            PYLEVIN_LU_DISPATCH(lu_decompose_n, n, a, n, permutation)
        }
    }

    void lu_solve_transposed(const double *lu, uint n, const uint *permutation, bool regular, double *b, double *work)
    {
        PYLEVIN_LU_DISPATCH(lu_solve_transposed_n, n, lu, n, permutation, regular, b, work)
    }
#undef PYLEVIN_LU_DISPATCH

    std::vector<uint> bessel_orders(const pylevin::array_int &ell)
    {
        std::vector<uint> orders(ell.size());
        for (uint i = 0; i < orders.size(); i++)
        {
            if (ell.data()[i] < 0)
            {
                throw std::range_error("Bessel orders must be non-negative");
            }
            orders[i] = ell.data()[i];
        }
        return orders;
    }

    void check_finite(const pylevin::array_double &values, const std::string &name)
    {
        for (size_t i = 0; i < static_cast<size_t>(values.size()); i++)
        {
            if (!is_finite(values.data()[i]))
            {
                throw std::range_error(name + " must be finite");
            }
        }
    }

    constexpr uint raised_orders[3][8] = {{0, 1}, {0, 1, 2, 3}, {0, 1, 2, 4, 3, 6, 5, 7}};

    void check_bounds(const pylevin::array_double &x_min, const pylevin::array_double &x_max)
    {
        for (size_t i = 0; i < static_cast<size_t>(x_min.size()); i++)
        {
            if (!(x_min.data()[i] <= x_max.data()[i]))
            {
                throw std::range_error("x_min must not be larger than x_max");
            }
        }
    }

    void check_non_negative(const pylevin::array_double &values, const std::string &name)
    {
        for (size_t i = 0; i < static_cast<size_t>(values.size()); i++)
        {
            if (!(values.data()[i] >= 0.0))
            {
                throw std::range_error(name + " must be non-negative for spherical Bessel functions (types 0, 2 and 4)");
            }
        }
    }
}

std::vector<uint> pylevin::integrand_indices(const std::optional<array_int> &integrand) const
{
    std::vector<uint> indices(size_variables);
    if (!integrand)
    {
        if (is_diagonal && size_variables != n_integrand)
        {
            throw std::range_error("The number of integrands must match the number of variables at which the integral is called in diagonal mode");
        }
        std::iota(indices.begin(), indices.end(), 0);
        return indices;
    }
    if (!is_diagonal)
    {
        throw std::range_error("integrand indices can only be given in diagonal mode");
    }
    if (integrand->size() != size_variables)
    {
        throw std::range_error("sizes of all arguments must match");
    }
    for (uint i = 0; i < size_variables; i++)
    {
        const std::int64_t index = integrand->data()[i];
        if (index < 0 || index >= n_integrand)
        {
            throw std::range_error("integrand indices must lie in [0, number of integrands)");
        }
        indices[i] = index;
    }
    return indices;
}

pylevin::pylevin(uint type_in, const array_double &x, const array_double &integrand, bool logx, bool logy, uint nthread, bool diagonal)
{
    if (type_in > 5)
    {
        throw std::invalid_argument("type must be 0, 1 (single), 2, 3 (double) or 4, 5 (triple Bessel functions)");
    }
    is_diagonal = diagonal;
    type = type_in;
    if (type < 2)
    {
        d = 2;
    }
    else
    {
        if (type < 4)
        {
            d = 4;
        }
        else
        {
            d = 8;
        }
    }
    N_thread_max = nthread;
    init_splines(x, integrand, logx, logy);
    set_levin(8, 32, 1e-3, false, false, 0.0);
}

pylevin::~pylevin() = default;

void pylevin::set_levin(uint n_col_in, uint maximum_number_bisections_in, double relative_accuracy_in, bool super_accurate_in, bool verbose, double tol_abs_in, double max_ratio_in, double non_oscillatory_in, bool store_first_call_in)
{
    if (n_col_in < 4)
    {
        throw std::invalid_argument("n_col_in must be at least 4");
    }
    tol_abs = tol_abs_in;
    store_first_call = store_first_call_in;
    max_ratio = max_ratio_in;
    non_oscillatory = non_oscillatory_in;
    n_col = (n_col_in + 1) / 2;
    n_col *= 2;
    maximum_number_subintervals = maximum_number_bisections_in;
    tol_rel = relative_accuracy_in;
    speak_to_me = verbose;
    super_accurate = super_accurate_in;
    bisection.clear();
    bisection_set = false;
    weights_precomp.clear();
    spline_moments.clear();
    grid_nodes.clear();
    sample_weights.clear();
    system_of_equations_set = false;
    lse_set.assign(N_thread_max, Collocation());
    lse_set_half.assign(N_thread_max, Collocation());
    if (!x_j_set.empty())
    {
        x_j_set.clear();
        x_j_set_half.clear();
    }
    x_j_set.resize(N_thread_max, std::vector<double>(n_col));
    x_j_set_half.resize(N_thread_max, std::vector<double>(n_col / 2));
    smooth_q = interpolatory_weights(n_col);
    smooth_q_half = interpolatory_weights(n_col / 2);
    const uint degree = n_col - 1;
    lobatto_cos.resize(n_col);
    lobatto_sin.resize(n_col);
    last_coefficient.resize(n_col);
    second_last_coefficient.resize(n_col);
    for (uint j = 0; j < n_col; j++)
    {
        const double theta = M_PI * j / degree;
        lobatto_cos[j] = std::cos(theta);
        lobatto_sin[j] = std::sin(theta);
        // c_m = (2 / degree) sum_j'' f_j cos(pi m j / degree), halved for m = degree, and the end nodes halved
        const double end = (j == 0 || j == degree) ? 0.5 : 1.0;
        last_coefficient[j] = 2.0 / degree * 0.5 * end * ((j % 2 == 0) ? 1.0 : -1.0);
        second_last_coefficient[j] = 2.0 / degree * end * ((j == 0) ? 1.0 : (j == degree) ? ((degree % 2 == 1) ? 1.0 : -1.0) : std::cos(M_PI * (degree - 1.0) * j / degree));
    }
    basis_vals_set.assign(N_thread_max, std::vector<double>(static_cast<size_t>(n_col) * n_col));
    basis_prime_vals_set.assign(N_thread_max, std::vector<double>(static_cast<size_t>(n_col) * n_col));
    basis_vals_half_set.assign(N_thread_max, std::vector<double>(static_cast<size_t>(n_col / 2) * (n_col / 2)));
    basis_prime_vals_half_set.assign(N_thread_max, std::vector<double>(static_cast<size_t>(n_col / 2) * (n_col / 2)));
    wA_set.assign(N_thread_max, std::vector<double>(d));
    wB_set.assign(N_thread_max, std::vector<double>(d));
    piece_weights_set.assign(N_thread_max, std::vector<double>());
#pragma omp parallel for num_threads(N_thread_max) schedule(auto) if (N_thread_max > 1)
    for (uint i_thread = 0; i_thread < N_thread_max; i_thread++)
    {
        for (uint col : {n_col, n_col / 2})
        {
            Collocation &lse = collocation(col, i_thread);
            const size_t n = static_cast<size_t>(d) * col;
            lse.factor.LU.assign(n * n, 0.0);
            lse.factor.E.assign(static_cast<size_t>(d) * d * col, 0.0);
            lse.factor.permutation.assign(n, 0);
            lse.F.assign(n, 0.0);
            lse.ce.assign(n, 0.0);
            lse.work.assign(n, 0.0);
        }
        setNodes_cheby(i_thread);
    }
    nodal_tables = make_nodal_tables(x_j_set[0]);
    nodal_tables_half = make_nodal_tables(x_j_set_half[0]);
}

void pylevin::init_splines(const array_double &x_in, const array_double &integrand_in, bool logx, bool logy)
{
    if (integrand_in.ndim() != 2 || integrand_in.shape(0) != x_in.size())
    {
        throw std::range_error("support dimensions must match integrand dimensions");
    }
    if (x_in.size() < 5)
    {
        throw std::range_error("the integrand needs at least 5 support points");
    }
    const auto integrand = integrand_in.unchecked<2>();
    if (!spline_coefficients.empty() && integrand.shape(1) != n_integrand)
    {
        throw std::range_error("If you update the integrand, they have to have the same shapes as in the constructor");
    }
    // an identical x with the same logx is the grid already stored (and checked)
    const bool same_grid = !x_integrand.empty() && logx == is_x_log && static_cast<size_t>(x_in.size()) == x_input.size() &&
                           std::memcmp(x_in.data(), x_input.data(), x_input.size() * sizeof(double)) == 0;
    if (!same_grid)
    {
        std::vector<double> x(x_in.data(), x_in.data() + x_in.size());
        for (uint i = 0; i < x.size(); i++)
        {
            if (!is_finite(x[i]) || (logx && x[i] <= 0.0))
            {
                throw std::range_error(logx ? "x must be finite and positive with logx" : "x must be finite");
            }
            if (logx)
            {
                x[i] = log(x[i]);
            }
            if (i > 0 && !(x[i] > x[i - 1]))
            {
                throw std::range_error("x must be strictly increasing");
            }
        }
        if (x != x_integrand)
        {
            spline_moments.clear();
            grid_nodes.clear();
            sample_weights.clear();
            x_integrand = std::move(x);
            factor_spline_grid();
            find_uniform_grid();
        }
        x_input.assign(x_in.data(), x_in.data() + x_in.size());
    }
    n_integrand = integrand.shape(1);
    is_x_log = logx;
    thread_state.resize(N_thread_max);
    for (ThreadState &state : thread_state)
    {
        state.segment = 0;
    }
    spline_coefficients.resize(n_integrand);
    spline_samples.resize(n_integrand);
    const bool defer_linear = !sample_weights.empty();
    std::vector<char> log_y(n_integrand); 
#pragma omp parallel num_threads(N_thread_max) if (n_integrand >= N_thread_max)
    {
        std::vector<double> secant(x_integrand.size() - 1), slope(x_integrand.size());
#pragma omp for schedule(static)
        for (uint i_integrand = 0; i_integrand < n_integrand; i_integrand++)
        {
            std::vector<double> &y = spline_samples[i_integrand];
            y.resize(x_integrand.size());
            bool positive = true;
            for (uint i = 0; i < y.size(); i++)
            {
                y[i] = integrand(i, i_integrand);
                positive = positive && y[i] > 0;
            }
            log_y[i_integrand] = logy && positive;
            if (log_y[i_integrand])
            {
                for (double &value : y)
                {
                    value = log(value);
                }
            }
            if (log_y[i_integrand] || !defer_linear)
            {
                set_spline_coefficients(i_integrand, y, secant, slope);
            }
        }
    }
    is_y_log.assign(log_y.begin(), log_y.end());
    spline_coefficients_stale = defer_linear && std::find(log_y.begin(), log_y.end(), 0) != log_y.end();
    const bool linear_y = std::find(log_y.begin(), log_y.end(), 0) != log_y.end();
    const bool any_log_y = std::find(log_y.begin(), log_y.end(), 1) != log_y.end();
    if (system_of_equations_set && ((linear_y && sample_weights.empty() && spline_moments.empty()) || (any_log_y && grid_nodes.empty())))
    {
        ensure_spline_coefficients();
        build_grid_tables(false);
    }
}

void pylevin::ensure_spline_coefficients()
{
    if (!spline_coefficients_stale)
    {
        return;
    }
#pragma omp parallel num_threads(N_thread_max) if (n_integrand >= N_thread_max)
    {
        std::vector<double> secant(x_integrand.size() - 1), slope(x_integrand.size());
#pragma omp for schedule(static)
        for (uint i_integrand = 0; i_integrand < n_integrand; i_integrand++)
        {
            if (!is_y_log[i_integrand])
            {
                set_spline_coefficients(i_integrand, spline_samples[i_integrand], secant, slope);
            }
        }
    }
    spline_coefficients_stale = false;
}

void pylevin::update_integrand(const array_double &x, const array_double &integrand, bool logx, bool logy)
{
    init_splines(x, integrand, logx, logy);
}

pylevin::array_double pylevin::get_integrand(const array_double &x_in)
{
    ensure_spline_coefficients();
    const double *x = x_in.data();
    array_double result_array({static_cast<size_t>(x_in.size()), static_cast<size_t>(n_integrand)});
    auto result = result_array.mutable_unchecked<2>();
#pragma omp parallel for num_threads(N_thread_max) schedule(auto) if (n_integrand >= N_thread_max)
    for (uint i_integrand = 0; i_integrand < n_integrand; i_integrand++)
    {
        for (uint i_x = 0; i_x < x_in.size(); i_x++)
        {
            result(i_x, i_integrand) = inhomogeneity(x[i_x], i_integrand, omp_get_thread_num());
        }
    }
    return result_array;
}

pybind11::tuple pylevin::get_quadrature()
{
    if (!system_of_equations_set)
    {
        throw std::runtime_error("The quadrature rule is stored by the first integration call (the second with store_first_call = False)");
    }
    array_int offsets_array(bisection.size() + 1);
    auto offsets = offsets_array.mutable_unchecked<1>();
    offsets(0) = 0;
    for (uint p = 0; p < bisection.size(); p++)
    {
        size_t nodes = 0;
        for (const std::vector<double> &weights : weights_precomp[p])
        {
            nodes += weights.size();
        }
        offsets(p + 1) = offsets(p) + nodes;
    }
    array_double x_array(offsets(bisection.size()));
    array_double weights_array(offsets(bisection.size()));
    double *x = x_array.mutable_data();
    double *weights = weights_array.mutable_data();
    for (uint p = 0; p < bisection.size(); p++)
    {
        size_t node = offsets(p);
        for (uint i_bisec = 0; i_bisec + 1 < bisection[p].size(); i_bisec++)
        {
            for (uint j = 0; j < weights_precomp[p][i_bisec].size(); j++, node++)
            {
                x[node] = map_y_to_x(x_j_set[0][j], bisection[p][i_bisec], bisection[p][i_bisec + 1]);
                weights[node] = weights_precomp[p][i_bisec][j];
            }
        }
    }
    return pybind11::make_tuple(x_array, weights_array, offsets_array);
}

bool pylevin::sph_bessel_upward(uint ell, double z, double &j_ell, double &j_ell_plus_1) const
{
    if (ell < 2 || ell > 406 || !(z > ell + 1.0))
    {
        return false;
    }
    const double s = std::sin(z), c = std::cos(z), inv_z = 1.0 / z;
    double j_lower = s * inv_z;               // j_0
    double j = (s * inv_z - c) * inv_z;      // j_1
    for (uint n = 1; n < ell; n++)
    {
        const double j_next = (2 * n + 1) * inv_z * j - j_lower;
        j_lower = j;
        j = j_next;
    }
    j_ell = j;
    j_ell_plus_1 = (2 * ell + 1) * inv_z * j - j_lower;
    return true;
}

double pylevin::bessel(uint ell, double z) const
{
    const bool spherical = type % 2 == 0;
    if (super_accurate)
    {
        return spherical ? boost::math::sph_bessel(ell, z) : boost::math::cyl_bessel_j(ell, z);
    }
    if (spherical)
    {
        double j_ell, j_ell_plus_1;
        if (sph_bessel_upward(ell, z, j_ell, j_ell_plus_1))
        {
            return j_ell;
        }
        return gsl_sf_bessel_jl(ell, z);
    }
    return gsl_sf_bessel_Jn(ell, z);
}

double pylevin::w_component(double x, uint count, const double *k, const uint *ell, uint i) const
{
    if (i >= (1u << count))
    {
        return 0.0;
    }
    double product = 1.0;
    for (uint n = 0; n < count; n++)
    {
        product *= bessel(ell[n] + ((raised_orders[count - 1][i] >> n) & 1), x * k[n]);
    }
    return product;
}

void pylevin::endpoint_w(double x, uint count, const double *k, const uint *ell, double *w, uint tid)
{
    ThreadState &state = thread_state[tid];
    if (state.w_call != call_counter || state.w_variable != state.variable)
    {
        state.w_call = call_counter;
        state.w_variable = state.variable;
        state.w_x.clear();
        state.w_values.clear();
    }
    for (size_t i = state.w_x.size(); i-- > 0;)
    {
        if (state.w_x[i] == x)
        {
            std::copy(state.w_values.begin() + i * d, state.w_values.begin() + (i + 1) * d, w);
            return;
        }
    }
    fill_w(x, count, k, ell, w);
    state.w_x.push_back(x);
    state.w_values.insert(state.w_values.end(), w, w + d);
}

void pylevin::fill_w(double x, uint count, const double *k, const uint *ell, double *w) const
{
    double lower[3], upper[3];
    const bool upward = type % 2 == 0 && !super_accurate;
    for (uint n = 0; n < count; n++)
    {
        if (upward && sph_bessel_upward(ell[n], x * k[n], lower[n], upper[n]))
        {
            continue;
        }
        lower[n] = bessel(ell[n], x * k[n]);
        upper[n] = bessel(ell[n] + 1, x * k[n]);
    }
    for (uint i = 0; i < (1u << count); i++)
    {
        double product = 1.0;
        for (uint n = 0; n < count; n++)
        {
            product *= ((raised_orders[count - 1][i] >> n) & 1) ? upper[n] : lower[n];
        }
        w[i] = product;
    }
}

double pylevin::A_matrix_single(uint i, uint j, double x, double k, uint ell)
{
    if (type > 1)
    {
        return 0.0;
    }

    if (i == j)
    {
        const double inv_x = 1.0 / x;
        if (i == 0)
        {
            return static_cast<double>(ell) * inv_x;
        }
        const double offset = (type == 0) ? 2.0 : 1.0;
        return -(static_cast<double>(ell) + offset) * inv_x;
    }

    return (i < j) ? -k : k;
}

double pylevin::A_matrix_double(uint i, uint j, double x, double k_1, double k_2, uint ell_1, uint ell_2)
{
    if (type == 2)
    {
        if (i + j == 3)
        {
            return 0.0;
        }
        if (i == 0 && j == 0)
        {
            return (ell_1 + ell_2) / x;
        }
        if (i == 1 && j == 1)
        {
            return -(static_cast<double>(ell_1) - static_cast<double>(ell_2) + 2.0) / x;
        }
        if (i == 2 && j == 2)
        {
            return (static_cast<double>(ell_1) - static_cast<double>(ell_2) - 2.0) / x;
        }
        if (i == 3 && j == 3)
        {
            return -(static_cast<double>(ell_1) + static_cast<double>(ell_2) + 4.0) / x;
        }
        if ((i == 1 && j == 0) || (i == 3 && j == 2))
        {
            return k_1;
        }
        if ((i == 2 && j == 0) || (i == 3 && j == 1))
        {
            return k_2;
        }
        if ((i == 0 && j == 1) || (i == 2 && j == 3))
        {
            return -k_1;
        }
        if ((i == 0 && j == 2) || (i == 1 && j == 3))
        {
            return -k_2;
        }
    }
    if (type == 3)
    {
        if (i + j == 3)
        {
            return 0.0;
        }
        if (i == 0 && j == 0)
        {
            return static_cast<double>(ell_1 + ell_2) / x;
        }
        if (i == 1 && j == 1)
        {
            return (static_cast<double>(ell_2) - static_cast<double>(ell_1) - 1.0) / x;
        }
        if (i == 2 && j == 2)
        {
            return (static_cast<double>(ell_1) - static_cast<double>(ell_2) - 1.0) / x;
        }
        if (i == 3 && j == 3)
        {
            return -(ell_1 + ell_2 + 2.0) / x;
        }
        if ((i == 1 && j == 0) || (i == 3 && j == 2))
        {
            return k_1;
        }
        if ((i == 2 && j == 0) || (i == 3 && j == 1))
        {
            return k_2;
        }
        if ((i == 0 && j == 1) || (i == 2 && j == 3))
        {
            return -k_1;
        }
        if ((i == 0 && j == 2) || (i == 1 && j == 3))
        {
            return -k_2;
        }
    }
    return 0.0;
}

double pylevin::A_matrix_triple(uint i, uint j, double x, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3)
{
    if (type == 4)
    {
        if (i == 0 && j == 1)
        {
            return -k_1;
        }
        if (i == 0 && j == 2)
        {
            return -k_2;
        }
        if (i == 0 && j == 3)
        {
            return -k_3;
        }
        if (i == 1 && j == 0)
        {
            return k_1;
        }
        if (j == 0 && i == 2)
        {
            return k_2;
        }
        if (j == 0 && i == 3)
        {
            return k_3;
        }
        if (i == 0 && j == 0)
        {
            return static_cast<double>(ell_1 + ell_2 + ell_3) / x;
        }
        if (i == 1 && j == 1)
        {
            return (static_cast<double>(ell_2 + ell_3) - static_cast<double>(ell_1) - 2.0) / x;
        }
        if (i == 2 && j == 2)
        {
            return (static_cast<double>(ell_1 + ell_3) - static_cast<double>(ell_2) - 2.0) / x;
        }
        if (i == 3 && j == 3)
        {
            return (static_cast<double>(ell_1 + ell_2) - static_cast<double>(ell_3) - 2.0) / x;
        }
        if (i == 1 && j == 4)
        {
            return -k_2;
        }
        if (j == 1 && i == 4)
        {
            return k_2;
        }
        if (i == 1 && j == 6)
        {
            return -k_3;
        }
        if (j == 1 && i == 6)
        {
            return k_3;
        }
        if (i == 2 && j == 4)
        {
            return -k_1;
        }
        if (j == 2 && i == 4)
        {
            return k_1;
        }
        if (i == 2 && j == 5)
        {
            return -k_3;
        }
        if (j == 2 && i == 5)
        {
            return k_3;
        }
        if (i == 3 && j == 5)
        {
            return -k_2;
        }
        if (j == 3 && i == 5)
        {
            return k_2;
        }
        if (i == 3 && j == 6)
        {
            return -k_1;
        }
        if (j == 3 && i == 6)
        {
            return k_1;
        }
        if (i == 4 && j == 7)
        {
            return -k_3;
        }
        if (j == 4 && i == 7)
        {
            return k_3;
        }
        if (i == 5 && j == 7)
        {
            return -k_1;
        }
        if (j == 5 && i == 7)
        {
            return k_1;
        }
        if (i == 6 && j == 7)
        {
            return -k_2;
        }
        if (j == 6 && i == 7)
        {
            return k_2;
        }
        if (i == 4 && j == 4)
        {
            return (static_cast<double>(ell_3) - static_cast<double>(ell_1 + ell_2) - 4.0) / x;
        }
        if (i == 5 && j == 5)
        {
            return (static_cast<double>(ell_1) - static_cast<double>(ell_2 + ell_3) - 4.0) / x;
        }
        if (i == 6 && j == 6)
        {
            return (static_cast<double>(ell_2) - static_cast<double>(ell_1 + ell_3) - 4.0) / x;
        }
        if (i == 7 && j == 7)
        {
            return (-static_cast<double>(ell_2 + ell_3 + ell_1) - 6.0) / x;
        }
        return 0.0;
    }
    if (type == 5)
    {
        if (i == 0 && j == 1)
        {
            return -k_1;
        }
        if (i == 0 && j == 2)
        {
            return -k_2;
        }
        if (i == 0 && j == 3)
        {
            return -k_3;
        }
        if (i == 1 && j == 0)
        {
            return k_1;
        }
        if (j == 0 && i == 2)
        {
            return k_2;
        }
        if (j == 0 && i == 3)
        {
            return k_3;
        }
        if (i == 0 && j == 0)
        {
            return static_cast<double>(ell_1 + ell_2 + ell_3) / x;
        }
        if (i == 1 && j == 1)
        {
            return (static_cast<double>(ell_2 + ell_3) - static_cast<double>(ell_1) - 1.0) / x;
        }
        if (i == 2 && j == 2)
        {
            return (static_cast<double>(ell_1 + ell_3) - static_cast<double>(ell_2) - 1.0) / x;
        }
        if (i == 3 && j == 3)
        {
            return (static_cast<double>(ell_1 + ell_2) - static_cast<double>(ell_3) - 1.0) / x;
        }
        if (i == 1 && j == 4)
        {
            return -k_2;
        }
        if (j == 1 && i == 4)
        {
            return k_2;
        }
        if (i == 1 && j == 6)
        {
            return -k_3;
        }
        if (j == 1 && i == 6)
        {
            return k_3;
        }
        if (i == 2 && j == 4)
        {
            return -k_1;
        }
        if (j == 2 && i == 4)
        {
            return k_1;
        }
        if (i == 2 && j == 5)
        {
            return -k_3;
        }
        if (j == 2 && i == 5)
        {
            return k_3;
        }
        if (i == 3 && j == 5)
        {
            return -k_2;
        }
        if (j == 3 && i == 5)
        {
            return k_2;
        }
        if (i == 3 && j == 6)
        {
            return -k_1;
        }
        if (j == 3 && i == 6)
        {
            return k_1;
        }
        if (i == 4 && j == 7)
        {
            return -k_3;
        }
        if (j == 4 && i == 7)
        {
            return k_3;
        }
        if (i == 5 && j == 7)
        {
            return -k_1;
        }
        if (j == 5 && i == 7)
        {
            return k_1;
        }
        if (i == 6 && j == 7)
        {
            return -k_2;
        }
        if (j == 6 && i == 7)
        {
            return k_2;
        }
        if (i == 4 && j == 4)
        {
            return (static_cast<double>(ell_3) - static_cast<double>(ell_1 + ell_2) - 2.0) / x;
        }
        if (i == 5 && j == 5)
        {
            return (static_cast<double>(ell_1) - static_cast<double>(ell_2 + ell_3) - 2.0) / x;
        }
        if (i == 6 && j == 6)
        {
            return (static_cast<double>(ell_2) - static_cast<double>(ell_1 + ell_3) - 2.0) / x;
        }
        if (i == 7 && j == 7)
        {
            return (-static_cast<double>(ell_2 + ell_3 + ell_1) - 3.0) / x;
        }
        return 0.0;
    }
    return 0.0;
}

void pylevin::setNodes_cheby(uint i)
{
    const double norm = -1.0 / cos(M_PI * ((1. + 2 * n_col) / (2 * n_col)));
    for (uint j = 0; j < n_col; j++)
    {
        x_j_set[i][j] = norm * cos((2. * (j + 1) - 1) / (2. * n_col) * M_PI + M_PI);
    }
    const double norm_half = -1.0 / cos(M_PI * ((1. + n_col) / n_col));
    for (uint j = 0; j < n_col / 2; j++)
    {
        x_j_set_half[i][j] = norm_half * cos((2. * (j + 1) - 1) / (n_col)*M_PI + M_PI);
    }
    for (uint j = 0; j < n_col; j++)
    {
        fill_chebyshev_basis(x_j_set[i][j], n_col,
                             basis_vals_set[i].data() + j * n_col,
                             basis_prime_vals_set[i].data() + j * n_col);
    }
    for (uint j = 0; j < n_col / 2; j++)
    {
        fill_chebyshev_basis(x_j_set_half[i][j], n_col / 2,
                             basis_vals_half_set[i].data() + j * (n_col / 2),
                             basis_prime_vals_half_set[i].data() + j * (n_col / 2));
    }
}

double pylevin::map_y_to_x(double y, double A, double B)
{
    return -(A * (y - 1.) - B * (y + 1.)) / 2;
}

double pylevin::inhomogeneity(double x, uint i_integrand, uint tid)
{
    if (is_x_log)
    {
        x = log_not_speculated(x);
    }
    if (!(x >= x_integrand.front() && x <= x_integrand.back()))
    {
        return 0.0;
    }
    uint &segment = thread_state[tid].segment;
    segment = segment_of(x, segment);
    const std::array<double, 4> &c = spline_coefficients[i_integrand][segment];
    const double t = x - x_integrand[segment];
    const double result = c[0] + t * (c[1] + t * (c[2] + t * c[3]));
    if (is_y_log[i_integrand])
    {
        return exp_not_speculated(result);
    }
    return result;
}

void pylevin::find_uniform_grid()
{
    // equally spaced x (or log x): segment_of finds the segment from its index instead of a binary search
    const size_t n = x_integrand.size();
    const double h = (x_integrand.back() - x_integrand.front()) / (n - 1);
    uniform_grid = true;
    for (size_t i = 1; i < n && uniform_grid; i++)
    {
        uniform_grid = std::abs(x_integrand[i] - x_integrand[i - 1] - h) <= 1e-6 * h;
    }
    grid_inverse_h = 1.0 / h;
}

uint pylevin::segment_of(double x, uint guess) const
{
    if (x >= x_integrand[guess] && x < x_integrand[guess + 1])
    {
        return guess;
    }
    if (uniform_grid)
    {
        const uint last = x_integrand.size() - 2;
        uint s = static_cast<uint>(std::min(std::max((x - x_integrand.front()) * grid_inverse_h, 0.0), static_cast<double>(last)));
        while (s > 0 && x < x_integrand[s])
        {
            s--;
        }
        while (s < last && x >= x_integrand[s + 1])
        {
            s++;
        }
        return s;
    }
    const uint upper = std::upper_bound(x_integrand.begin(), x_integrand.end(), x) - x_integrand.begin();
    return std::min<uint>(upper - 1, x_integrand.size() - 2);
}

void pylevin::set_F(double *F_stacked, uint j, uint col, double half_BA, double x, uint i_integrand, uint tid, const DerivSpec *spec)
{
    if (spec)
    {
        double c[8];
        derivative_coefficients(x, *spec, c);
        const double f = half_BA * inhomogeneity(x, i_integrand, tid);
        for (uint i = 0; i < d; i++)
            F_stacked[i * col + j] = c[i] * f;
    }
    else
    {
        F_stacked[j] = half_BA * inhomogeneity(x, i_integrand, tid);
    }
}

void pylevin::fill_F(double A, double B, uint col, uint i_integrand, const DerivSpec *spec)
{
    const uint tid = current_thread;
    const double half_BA = (B - A) / 2.0;
    const std::vector<double> &x_j = (col == n_col) ? x_j_set[tid] : x_j_set_half[tid];
    Collocation &lse = collocation(col, tid);
    for (uint j = 0; j < col; j++)
    {
        set_F(lse.F.data(), j, col, half_BA, map_y_to_x(x_j[j], A, B), i_integrand, tid, spec);
    }
}

pylevin::NodalTables pylevin::make_nodal_tables(const std::vector<double> &y)
{
    const uint col = y.size();
    std::vector<double> w(col, 1.0);
    for (uint j = 0; j < col; j++)
        for (uint m = 0; m < col; m++)
            if (m != j)
                w[j] /= y[j] - y[m];
    NodalTables tables;
    tables.D.assign(static_cast<size_t>(col) * col, 0.0);
    for (uint j = 0; j < col; j++)
    {
        double diagonal = 0.0;
        for (uint m = 0; m < col; m++)
        {
            if (m == j)
                continue;
            tables.D[j * col + m] = w[m] / w[j] / (y[j] - y[m]);
            diagonal -= tables.D[j * col + m];
        }
        tables.D[j * col + j] = diagonal;
    }
    tables.D2.assign(static_cast<size_t>(col) * col, 0.0);
    for (uint j = 0; j < col; j++)
        for (uint c = 0; c < col; c++)
            for (uint m = 0; m < col; m++)
                tables.D2[j * col + m] += tables.D[j * col + c] * tables.D[c * col + m];
    auto end_weights = [&](double end)
    {
        std::vector<double> weights(col, 0.0);
        for (uint j = 0; j < col; j++)
        {
            if (y[j] == end)
            {
                weights[j] = 1.0;
                return weights;
            }
        }
        double sum = 0.0;
        for (uint j = 0; j < col; j++)
        {
            weights[j] = w[j] / (end - y[j]);
            sum += weights[j];
        }
        for (double &weight : weights)
            weight /= sum;
        return weights;
    };
    tables.end_B = end_weights(1.0);
    tables.end_A = end_weights(-1.0);
    return tables;
}

bool pylevin::split_collocation(Factor &factor, uint col, const double *k) const
{
    const std::vector<double> &E = factor.E;
    const uint count = (d == 2) ? 1 : (d == 4) ? 2 : 3;
    const uint *mask = raised_orders[count - 1];
    uint component[8];
    for (uint i = 0; i < d; i++)
        component[mask[i]] = i;
    for (uint n = count; n-- > 0;)
    {
        const uint bit = 1u << n;
        bool separated = true;
        for (uint signs = 0; signs < (1u << count); signs++)
        {
            double omega = 0.0;
            for (uint m = 0; m < count; m++)
                if (m != n)
                    omega += (signs & (1u << m)) ? -k[m] : k[m];
            separated = separated && std::abs(k[n] * k[n] - omega * omega) >= 0.1 * k[n] * k[n];
        }
        if (count > 1 && !separated)
            continue;
        uint *upper = factor.upper, *lower = factor.lower;
        for (uint i = 0, a = 0; i < d; i++)
        {
            if (!(mask[i] & bit))
            {
                upper[a] = i;
                lower[a++] = component[mask[i] | bit];
            }
        }
        const double beta = E[(upper[0] * d + lower[0]) * col], gamma = E[(lower[0] * d + upper[0]) * col];
        bool coupled = std::abs(beta * gamma) >= 1.0;
        for (uint a = 0; a < d / 2 && coupled; a++)
        {
            for (uint b = 0; b < d / 2 && coupled; b++)
            {
                for (uint j = 0; j < col && coupled; j++)
                {
                    coupled = E[(upper[a] * d + lower[b]) * col + j] == ((a == b) ? beta : 0.0) &&
                              E[(lower[a] * d + upper[b]) * col + j] == ((a == b) ? gamma : 0.0);
                }
            }
        }
        if (coupled)
        {
            factor.beta = beta;
            factor.gamma = gamma;
            return true;
        }
    }
    return false;
}

void pylevin::solve_collocation_transposed(const Factor &factor, uint col, const double *wA, const double *wB, double *v, double *work) const
{
    if (!factor.blocked)
    {
        for (uint i = 0; i < d; i++)
        {
            for (uint m = 0; m < col; m++)
            {
                v[i * col + m] = wB[i] - ((m % 2 == 0) ? wA[i] : -wA[i]);
            }
        }
        lu_solve_transposed(factor.LU.data(), d * col, factor.permutation.data(), factor.regular, v, work);
        return;
    }
    const NodalTables &tables = nodal(col);
    const std::vector<double> &E = factor.E;
    const uint half = d / 2, size = half * col;
    const double beta = factor.beta;
    const uint *upper = factor.upper, *lower = factor.lower;
    auto rho = [&](uint i, uint j)
    { return wB[i] * tables.end_B[j] - wA[i] * tables.end_A[j]; };
    double *z = work;
    for (uint b = 0; b < half; b++)
    {
        const uint lower_b = lower[b];
        for (uint m = 0; m < col; m++)
        {
            double P_1rho_2 = 0.0;
            for (uint j = 0; j < col; j++)
                P_1rho_2 += tables.D[j * col + m] * rho(lower_b, j);
            for (uint a = 0; a < half; a++)
                P_1rho_2 += E[(upper[a] * d + upper[b]) * col + m] * rho(lower[a], m);
            z[b * col + m] = rho(upper[b], m) - P_1rho_2 / beta;
        }
    }
    lu_solve_transposed(factor.LU.data(), size, factor.permutation.data(), factor.regular, z, work + size);
    for (uint b = 0; b < half; b++)
    {
        const uint lower_b = lower[b];
        for (uint m = 0; m < col; m++)
        {
            double P_2z = 0.0;
            for (uint j = 0; j < col; j++)
                P_2z += tables.D[j * col + m] * z[b * col + j];
            for (uint a = 0; a < half; a++)
                P_2z += E[(lower[a] * d + lower_b) * col + m] * z[a * col + m];
            v[lower_b * col + m] = beta * z[b * col + m];
            v[upper[b] * col + m] = rho(lower_b, m) / beta - P_2z;
        }
    }
}

pylevin::SharedPiece *pylevin::shared_piece(double A, double B, uint col)
{
    if (!share_pieces)
    {
        return nullptr;
    }
    ThreadState &state = thread_state[current_thread];
    if (state.shared_call != call_counter || state.shared_variable != state.variable)
    {
        state.shared_call = call_counter;
        state.shared_variable = state.variable;
        state.shared_used = 0;
        state.shared_hint = 0;
    }
    const uint n = state.shared_used;
    for (uint t = 0; t < ((state.integrand == 0) ? 0 : n); t++)
    {
        uint i = state.shared_hint + t;
        if (i >= n)
            i -= n;
        SharedPiece &piece = state.shared[i];
        if (piece.A == A && piece.B == B && piece.col == col)
        {
            state.shared_hint = (i + 1 < n) ? i + 1 : 0;
            return &piece;
        }
    }
    if (state.shared.size() == n)
    {
        state.shared.emplace_back();
    }
    SharedPiece &piece = state.shared[n];
    piece.A = A;
    piece.B = B;
    piece.col = col;
    piece.smooth = piece.has_lse = piece.has_weights = piece.has_envelope = false;
    state.shared_used = n + 1;
    return &piece;
}

template <typename AMatrix>
void pylevin::factor_LSE(double A, double B, uint col, uint i_integrand, const double *k, const AMatrix &a_matrix, const DerivSpec *spec)
{
    uint tid = current_thread;
    Collocation &lse = collocation(col, tid);
    const uint n = d * col;
    const double half_BA = (B - A) / 2.0;
    const std::vector<double> &x_j = (col == n_col) ? x_j_set[tid] : x_j_set_half[tid];
    const std::vector<double> &basis_vals = (col == n_col) ? basis_vals_set[tid] : basis_vals_half_set[tid];
    const std::vector<double> &basis_prime_vals = (col == n_col) ? basis_prime_vals_set[tid] : basis_prime_vals_half_set[tid];
    Factor &factor = lse.factor;
    std::vector<double> &E = factor.E;
    for (uint j = 0; j < col; j++)
    {
        const double x = map_y_to_x(x_j[j], A, B);
        set_F(lse.F.data(), j, col, half_BA, x, i_integrand, tid, spec);
        for (uint i = 0; i < d; i++)
            for (uint q = 0; q < d; q++)
                E[(i * d + q) * col + j] = half_BA * a_matrix(q, i, x);
    }
    factor.blocked = split_collocation(factor, col, k);
    if (factor.blocked)
    {
        const NodalTables &tables = nodal(col);
        const uint half = d / 2, size = half * col;
        const uint *upper = factor.upper, *lower = factor.lower;
        const double beta_gamma = factor.beta * factor.gamma;
        double *S = factor.LU.data();
        for (uint a = 0; a < half; a++)
        {
            const uint lower_a = lower[a];
            for (uint b = 0; b < half; b++)
            {
                const double *E_1 = &E[(upper[a] * d + upper[b]) * col];
                const double *E_2 = &E[(lower_a * d + lower[b]) * col];
                for (uint j = 0; j < col; j++)
                {
                    double *row = S + static_cast<size_t>(a * col + j) * size + b * col;
                    const double *D_j = tables.D.data() + j * col;
                    const double *D2_j = tables.D2.data() + j * col;
                    for (uint m = 0; m < col; m++)
                        row[m] = -D_j[m] * (E_1[m] + E_2[j]);
                    if (a == b)
                    {
                        for (uint m = 0; m < col; m++)
                            row[m] -= D2_j[m];
                        row[j] += beta_gamma;
                    }
                    double diagonal = 0.0;
                    for (uint c = 0; c < half; c++)
                        diagonal += E[(lower_a * d + lower[c]) * col + j] * E[(upper[c] * d + upper[b]) * col + j];
                    row[j] -= diagonal;
                }
            }
        }
        factor.regular = lu_decompose(S, size, factor.permutation.data());
    }
    else
    {
        for (uint j = 0; j < col; j++)
        {
            const double *basis = basis_vals.data() + j * col;
            const double *basis_prime = basis_prime_vals.data() + j * col;
            for (uint i = 0; i < d; i++)
            {
                // row i col + j of G: the block q holds half_BA A_qi T_m(x_j), plus T_m'(x_j) on the diagonal block
                double *row = factor.LU.data() + static_cast<size_t>(i * col + j) * n;
                for (uint q = 0; q < d; q++)
                {
                    const double A_qi = E[(i * d + q) * col + j];
                    double *block = row + q * col;
                    if (q == i)
                    {
                        for (uint m = 0; m < col; m++)
                            block[m] = A_qi * basis[m] + basis_prime[m];
                    }
                    else
                    {
                        for (uint m = 0; m < col; m++)
                            block[m] = A_qi * basis[m];
                    }
                }
            }
        }
        factor.regular = lu_decompose(factor.LU.data(), n, factor.permutation.data());
    }
}

template <typename AMatrix>
double pylevin::integrate_levin(double A, double B, uint col, uint i_integrand, uint count, const double *k, const uint *ell,
                                const AMatrix &a_matrix)
{
    if (A == B)
    {
        return 0.;
    }
    double k_sum = 0.0;
    for (uint n = 0; n < count; n++)
    {
        k_sum += k[n];
    }
    DerivSpec spec;
    const bool deriv = derivative_spec(count, k, ell, spec);
    uint tid = current_thread;
    SharedPiece *shared = shared_piece(A, B, col);
    if (is_non_oscillatory(A, B, k_sum))
    {
        std::vector<double> &w0 = shared ? shared->w0 : thread_state[tid].w0;
        if (!shared || !shared->smooth)
        {
            const std::vector<double> &nodes = (col == n_col) ? x_j_set[tid] : x_j_set_half[tid];
            w0.resize(col);
            for (uint j = 0; j < col; j++)
            {
                const double x = map_y_to_x(nodes[j], A, B);
                w0[j] = deriv ? derivative_value(x, spec) : w_component(x, count, k, ell, 0);
            }
            if (shared)
                shared->smooth = true;
        }
        return smooth_integral(A, B, col, i_integrand, w0.data(), storing_weights(col));
    }
    const double *v;
    if (shared && shared->has_lse)
    {
        fill_F(A, B, col, i_integrand, deriv ? &spec : nullptr);
        v = shared->adjoint.data();
    }
    else
    {
        factor_LSE(A, B, col, i_integrand, k, a_matrix, deriv ? &spec : nullptr);
        double *wA = wA_set[tid].data(), *wB = wB_set[tid].data();
        endpoint_w(A, count, k, ell, wA, tid);
        endpoint_w(B, count, k, ell, wB, tid);
        Collocation &lse = collocation(col, tid);
        solve_collocation_transposed(lse.factor, col, wA, wB, lse.ce.data(), lse.work.data());
        v = lse.ce.data();
        if (shared)
        {
            shared->adjoint.assign(v, v + d * col);
            shared->has_lse = true;
        }
    }
    std::vector<double> &F = collocation(col, tid).F;
    // calls without derivatives set component 0 only and rely on the others being zero
    const uint n_F = deriv ? d * col : col;
    double result = 0.0;
    for (uint a = 0; a < n_F; a++)
    {
        result += v[a] * F[a];
    }
    if (deriv)
    {
        std::fill(F.begin() + col, F.end(), 0.0);
    }
    if (storing_weights(col))
    {
        if (shared && shared->has_weights)
        {
            weights_target(i_integrand, tid) = shared->weights;
        }
        else
        {
            store_levin_weights(A, B, i_integrand, v, deriv ? &spec : nullptr);
            if (shared)
            {
                shared->weights = weights_target(i_integrand, tid);
                shared->has_weights = true;
            }
        }
    }
    return result;
}

double pylevin::integrate_single(double A, double B, uint col, uint i_integrand, double k, uint ell)
{
    return integrate_levin(A, B, col, i_integrand, 1, &k, &ell, [&](uint q, uint i, double x)
                           { return A_matrix_single(q, i, x, k, ell); });
}

double pylevin::integrate_double(double A, double B, uint col, uint i_integrand, double k_1, double k_2, uint ell_1, uint ell_2)
{
    const double k[2] = {k_1, k_2};
    const uint ell[2] = {ell_1, ell_2};
    return integrate_levin(A, B, col, i_integrand, 2, k, ell, [&](uint q, uint i, double x)
                           { return A_matrix_double(q, i, x, k_1, k_2, ell_1, ell_2); });
}

double pylevin::integrate_triple(double A, double B, uint col, uint i_integrand, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3)
{
    const double k[3] = {k_1, k_2, k_3};
    const uint ell[3] = {ell_1, ell_2, ell_3};
    return integrate_levin(A, B, col, i_integrand, 3, k, ell, [&](uint q, uint i, double x)
                           { return A_matrix_triple(q, i, x, k_1, k_2, k_3, ell_1, ell_2, ell_3); });
}

double pylevin::integrate_lse_set(uint i_integrand, uint tid)
{
    const uint p = precomp_index(i_integrand, tid);
    double result = 0.0;
    if (!sample_weights.empty() && !is_y_log[i_integrand])
    {
        const SampleWeights &row = sample_weights[p];
        const double *y = spline_samples[i_integrand].data() + row.start;
        for (uint a = 0; a < row.weight.size(); a++)
        {
            result += row.weight[a] * y[a];
        }
        return result;
    }
    if (!spline_moments.empty() && !is_y_log[i_integrand])
    {
        const std::vector<std::array<double, 4>> &coefficients = spline_coefficients[i_integrand];
        for (const SplineMoment &entry : spline_moments[p])
        {
            const std::array<double, 4> &c = coefficients[entry.segment];
            result += entry.moment[0] * c[0] + entry.moment[1] * c[1] + entry.moment[2] * c[2] + entry.moment[3] * c[3];
        }
        return result;
    }
    if (!grid_nodes.empty() && is_y_log[i_integrand])
    {
        const std::vector<std::array<double, 4>> &coefficients = spline_coefficients[i_integrand];
        for (const GridNode &node : grid_nodes[p])
        {
            const std::array<double, 4> &c = coefficients[node.segment];
            result += node.weight * exp(c[0] + node.t * (c[1] + node.t * (c[2] + node.t * c[3])));
        }
        return result;
    }
    for (uint i_bisec = 0; i_bisec + 1 < bisection[p].size(); i_bisec++)
    {
        const double A = bisection[p][i_bisec];
        const double B = bisection[p][i_bisec + 1];
        const std::vector<double> &weights = weights_precomp[p][i_bisec];
        for (uint j = 0; j < weights.size(); j++)
        {
            result += weights[j] * inhomogeneity(map_y_to_x(x_j_set[tid][j], A, B), i_integrand, tid);
        }
    }
    return result;
}

void pylevin::check_call(const pybind11::array_t<double> &result) const
{
    if (bisection_set && bisection.size() != (is_diagonal ? size_variables : static_cast<size_t>(size_variables) * n_integrand))
    {
        throw std::invalid_argument("the number of integrals must be the same as in the first call, whose subintervals and "
                                    "rules are stored (they also hold only for the same bounds, k and ell); call set_levin "
                                    "or create a new instance for other integrals");
    }
    const bool shape_ok = is_diagonal ? (result.ndim() == 1 && result.shape(0) == size_variables)
                                      : (result.ndim() == 2 && result.shape(0) == size_variables && result.shape(1) == n_integrand);
    if (!shape_ok)
    {
        throw std::invalid_argument(is_diagonal ? "result must have shape (M,) in diagonal mode, for M integration bounds"
                                                : "result must have shape (M, N), for M integration bounds and N integrands");
    }
    if (!result.writeable())
    {
        throw std::invalid_argument("result must be writeable");
    }
}

uint pylevin::precomp_index(uint i_integrand, uint tid) const
{
    const uint variable = thread_state[tid].variable;
    return is_diagonal ? variable : i_integrand * size_variables + variable;
}

double pylevin::unresolved_error(double A, double B, uint i_integrand, const std::function<double(double)> &envelope)
{
    const uint tid = current_thread;
    SharedPiece *shared = shared_piece(A, B, std::numeric_limits<uint>::max());
    const bool new_envelope = !shared || !shared->has_envelope;
    double envelope_integral = 0.0, last = 0.0, second_last = 0.0;
    for (uint j = 0; j < n_col; j++)
    {
        const double x = map_y_to_x(lobatto_cos[j], A, B);
        const double value = inhomogeneity(x, i_integrand, tid);
        last += last_coefficient[j] * value;
        second_last += second_last_coefficient[j] * value;
        if (new_envelope)
            envelope_integral += lobatto_sin[j] * envelope(x);
    }
    if (new_envelope)
    {
        envelope_integral *= (B - A) / 2.0 * M_PI / (n_col - 1);
        if (shared)
        {
            shared->envelope_integral = envelope_integral;
            shared->has_envelope = true;
        }
    }
    else
    {
        envelope_integral = shared->envelope_integral;
    }
    return 2.0 * (std::abs(last) + std::abs(second_last)) * envelope_integral;
}

bool pylevin::is_non_oscillatory(double A, double B, double k_sum) const
{
    return A == 0.0 || (non_oscillatory > 0.0 && k_sum * (B - A) < non_oscillatory);
}

double pylevin::smooth_integral(double A, double B, uint col, uint i_integrand, const double *w0, bool store)
{
    const uint tid = current_thread;
    const std::vector<double> &nodes = (col == n_col) ? x_j_set[tid] : x_j_set_half[tid];
    const std::vector<double> &q = (col == n_col) ? smooth_q : smooth_q_half;
    const double half_BA = (B - A) / 2.0;
    std::vector<double> *stored = nullptr;
    if (store)
    {
        stored = &weights_target(i_integrand, tid);
        stored->assign(col, 0.0);
    }
    double result = 0.0;
    for (uint j = 0; j < col; j++)
    {
        const double x = map_y_to_x(nodes[j], A, B);
        const double weight = half_BA * q[j] * w0[j];
        if (stored)
        {
            (*stored)[j] = weight;
        }
        result += weight * inhomogeneity(x, i_integrand, tid);
    }
    return result;
}

bool pylevin::storing_weights(uint col) const
{
    if (!bisection_set)
    {
        return store_first_call && col == n_col;
    }
    return !system_of_equations_set;
}

std::vector<double> &pylevin::weights_target(uint i_integrand, uint tid)
{
    if (!bisection_set)
    {
        return piece_weights_set[tid];
    }
    return weights_precomp[precomp_index(i_integrand, tid)][thread_state[tid].piece];
}

void pylevin::store_levin_weights(double A, double B, uint i_integrand, const double *v, const DerivSpec *spec)
{
    uint tid = current_thread;
    const double half_BA = (B - A) / 2.0;
    std::vector<double> &weights = weights_target(i_integrand, tid);
    weights.resize(n_col);
    if (spec)
    {
        double c[8];
        for (uint j = 0; j < n_col; j++)
        {
            derivative_coefficients(map_y_to_x(x_j_set[tid][j], A, B), *spec, c);
            double sum = 0.0;
            for (uint i = 0; i < d; i++)
                sum += c[i] * v[i * n_col + j];
            weights[j] = half_BA * sum;
        }
        return;
    }
    for (uint j = 0; j < n_col; j++)
    {
        weights[j] = half_BA * v[j];
    }
}

void pylevin::build_grid_tables(bool fold_samples)
{
    const bool linear_y = std::find(is_y_log.begin(), is_y_log.end(), false) != is_y_log.end();
    const bool log_y = std::find(is_y_log.begin(), is_y_log.end(), true) != is_y_log.end();
    spline_moments.assign(linear_y ? bisection.size() : 0, std::vector<SplineMoment>());
    grid_nodes.assign(log_y ? bisection.size() : 0, std::vector<GridNode>());
#pragma omp parallel for num_threads(N_thread_max) schedule(auto)
    for (uint p = 0; p < bisection.size(); p++)
    {
        const std::vector<double> &nodes = x_j_set[omp_get_thread_num()];
        uint segment = 0;
        for (uint i_bisec = 0; i_bisec + 1 < bisection[p].size(); i_bisec++)
        {
            const std::vector<double> &weights = weights_precomp[p][i_bisec];
            for (uint j = 0; j < weights.size(); j++)
            {
                double x = map_y_to_x(nodes[j], bisection[p][i_bisec], bisection[p][i_bisec + 1]);
                if (is_x_log)
                {
                    x = log(x);
                }
                if (!(x >= x_integrand.front() && x <= x_integrand.back()))
                {
                    continue;
                }
                segment = segment_of(x, segment);
                const double t = x - x_integrand[segment];
                if (log_y)
                {
                    grid_nodes[p].push_back({segment, t, weights[j]});
                }
                if (linear_y)
                {
                    std::vector<SplineMoment> &moments = spline_moments[p];
                    if (moments.empty() || moments.back().segment != segment)
                    {
                        moments.push_back({segment, {0.0, 0.0, 0.0, 0.0}});
                    }
                    double term = weights[j];
                    for (double &moment : moments.back().moment)
                    {
                        moment += term;
                        term *= t;
                    }
                }
            }
        }
    }
    if (!linear_y || !fold_samples)
    {
        sample_weights.clear();
        return;
    }
    sample_weights.assign(bisection.size(), SampleWeights());
#pragma omp parallel num_threads(N_thread_max)
    {
        const uint n = x_integrand.size();
        std::vector<double> g_y(n * fold_block, 0.0), g_s(n * fold_block, 0.0), g_m((n - 1) * fold_block, 0.0);
        const std::vector<SplineMoment> *moments[fold_block];
        SampleWeights *rows[fold_block];
        const uint n_block = (bisection.size() + fold_block - 1) / fold_block;
#pragma omp for schedule(auto)
        for (uint block = 0; block < n_block; block++)
        {
            const uint p_0 = block * fold_block;
            const uint count = std::min<uint>(fold_block, bisection.size() - p_0);
            for (uint b = 0; b < count; b++)
            {
                moments[b] = &spline_moments[p_0 + b];
                rows[b] = &sample_weights[p_0 + b];
            }
            fold_spline_moments(moments, rows, count, g_y, g_s, g_m);
        }
    }
    size_t sample_total = 0, moment_total = 0;
    for (uint p = 0; p < bisection.size(); p++)
    {
        sample_total += sample_weights[p].weight.size();
        moment_total += 4 * spline_moments[p].size();
    }
    const size_t linear_integrands = std::count(is_y_log.begin(), is_y_log.end(), false);
    if (sample_total <= moment_total + 8 * linear_integrands * x_integrand.size())
    {
        spline_moments.clear();
    }
    else
    {
        sample_weights.clear();
    }
}

void pylevin::fold_spline_moments(const std::vector<SplineMoment> *const *moments, SampleWeights *const *rows, uint count,
                                  std::vector<double> &g_y, std::vector<double> &g_s, std::vector<double> &g_m) const
{
    constexpr uint L = fold_block;
    const std::vector<double> &x = x_integrand;
    const std::vector<double> &h = spline_h;
    const std::vector<double> &inverse_h = spline_inverse_h;
    const uint n = x.size();
    constexpr uint margin = 64;
    uint first = n, low = n, high = 0;
    uint start[L], stop[L];
    for (uint b = 0; b < count; b++)
    {
        rows[b]->weight.clear();
        stop[b] = 0;
        if (moments[b]->empty())
        {
            continue;
        }
        uint lane_first = n, lane_last = 0;
        for (const SplineMoment &entry : *moments[b])
        {
            const uint i = entry.segment;
            const double ih = inverse_h[i];
            g_y[i * L + b] += entry.moment[0];
            g_s[i * L + b] += entry.moment[1] - 2.0 * ih * entry.moment[2] + ih * ih * entry.moment[3];
            g_s[(i + 1) * L + b] += -ih * entry.moment[2] + ih * ih * entry.moment[3];
            g_m[i * L + b] += 3.0 * ih * entry.moment[2] - 2.0 * ih * ih * entry.moment[3];
            lane_first = std::min(lane_first, i);
            lane_last = std::max(lane_last, i + 1);
        }
        start[b] = (lane_first > margin) ? lane_first - margin : 0;
        stop[b] = std::min(n, lane_last + 1 + margin);
        first = std::min(first, lane_first);
        // g_y on [start, stop) needs g_m on [low, high] and g_s on [low, high + 1]
        low = std::min(low, (start[b] > 0) ? start[b] - 1 : 0);
        high = std::max(high, std::min(stop[b] - 1, n - 2));
    }
    if (first == n)
    {
        return;
    }
    if (first == 0)
    {
        for (uint b = 0; b < L; b++)
            g_s[b] *= spline_inverse_pivot[0];
    }
    for (uint i = std::max(first, 1u); i < n; i++)
    {
        const double upper = spline_upper[i - 1], pivot = spline_inverse_pivot[i];
        for (uint b = 0; b < L; b++)
            g_s[i * L + b] = (g_s[i * L + b] - upper * g_s[(i - 1) * L + b]) * pivot;
    }
    for (uint i = n - 1; i-- > low;)
    {
        const double multiplier = spline_multiplier[i + 1];
        for (uint b = 0; b < L; b++)
            g_s[i * L + b] -= multiplier * g_s[(i + 1) * L + b];
    }
    const double start_width = x[2] - x[0];
    const double end_width = x[n - 1] - x[n - 3];
    if (low <= 1)
    {
        const double c_0 = (h[0] + 2.0 * start_width) * h[1] / start_width, c_1 = h[0] * h[0] / start_width;
        for (uint b = 0; b < L; b++)
        {
            g_m[b] += c_0 * g_s[b];
            g_m[L + b] += c_1 * g_s[b];
        }
    }
    for (uint i = std::max(low, 1u); i <= std::min(high + 1, n - 2); i++)
    {
        const double c_left = 3.0 * h[i], c_right = 3.0 * h[i - 1];
        for (uint b = 0; b < L; b++)
        {
            g_m[(i - 1) * L + b] += c_left * g_s[i * L + b];
            g_m[i * L + b] += c_right * g_s[i * L + b];
        }
    }
    if (high + 3 >= n)
    {
        const double c_0 = h[n - 2] * h[n - 2] / end_width, c_1 = (2.0 * end_width + h[n - 2]) * h[n - 3] / end_width;
        for (uint b = 0; b < L; b++)
        {
            g_m[(n - 3) * L + b] += c_0 * g_s[(n - 1) * L + b];
            g_m[(n - 2) * L + b] += c_1 * g_s[(n - 1) * L + b];
        }
    }
    for (uint i = low; i <= high; i++)
    {
        const double ih = inverse_h[i];
        for (uint b = 0; b < L; b++)
        {
            g_y[(i + 1) * L + b] += ih * g_m[i * L + b];
            g_y[i * L + b] -= ih * g_m[i * L + b];
        }
    }
    for (uint b = 0; b < count; b++)
    {
        if (stop[b] == 0)
        {
            continue;
        }
        rows[b]->start = start[b];
        rows[b]->weight.resize(stop[b] - start[b]);
        for (uint j = start[b]; j < stop[b]; j++)
            rows[b]->weight[j - start[b]] = g_y[j * L + b];
    }
    const uint touched = std::min(low, first);
    const uint lowest = (touched > 0) ? touched - 1 : 0;
    std::fill(g_y.begin() + lowest * L, g_y.end(), 0.0);
    std::fill(g_s.begin() + lowest * L, g_s.end(), 0.0);
    std::fill(g_m.begin() + lowest * L, g_m.end(), 0.0);
}

void pylevin::factor_spline_grid()
{
    const std::vector<double> &x = x_integrand;
    const uint n = x.size();
    spline_h.resize(n - 1);
    spline_inverse_h.resize(n - 1);
    for (uint i = 0; i + 1 < n; i++)
    {
        spline_h[i] = x[i + 1] - x[i];
        spline_inverse_h[i] = 1.0 / spline_h[i];
    }
    std::vector<double> lower(n, 0.0), diagonal(n);
    spline_upper.assign(n, 0.0);
    diagonal[0] = spline_h[1];
    spline_upper[0] = x[2] - x[0];
    for (uint i = 1; i + 1 < n; i++)
    {
        lower[i] = spline_h[i];
        diagonal[i] = 2.0 * (spline_h[i - 1] + spline_h[i]);
        spline_upper[i] = spline_h[i - 1];
    }
    lower[n - 1] = x[n - 1] - x[n - 3];
    diagonal[n - 1] = spline_h[n - 3];
    spline_multiplier.assign(n, 0.0);
    spline_inverse_pivot.resize(n);
    spline_inverse_pivot[0] = 1.0 / diagonal[0];
    for (uint i = 1; i < n; i++)
    {
        spline_multiplier[i] = lower[i] * spline_inverse_pivot[i - 1];
        spline_inverse_pivot[i] = 1.0 / (diagonal[i] - spline_multiplier[i] * spline_upper[i - 1]);
    }
}

void pylevin::set_spline_coefficients(uint i_integrand, const std::vector<double> &y, std::vector<double> &m, std::vector<double> &slope)
{
    const std::vector<double> &x = x_integrand;
    const std::vector<double> &h = spline_h;
    const uint n = x.size();
    for (uint i = 0; i + 1 < n; i++)
    {
        m[i] = (y[i + 1] - y[i]) * spline_inverse_h[i];
    }
    const double start = x[2] - x[0];
    const double end = x[n - 1] - x[n - 3];
    slope[0] = ((h[0] + 2.0 * start) * h[1] * m[0] + h[0] * h[0] * m[1]) / start;
    for (uint i = 1; i + 1 < n; i++)
    {
        slope[i] = 3.0 * (h[i] * m[i - 1] + h[i - 1] * m[i]);
    }
    slope[n - 1] = (h[n - 2] * h[n - 2] * m[n - 3] + (2.0 * end + h[n - 2]) * h[n - 3] * m[n - 2]) / end;
    for (uint i = 1; i < n; i++)
    {
        slope[i] -= spline_multiplier[i] * slope[i - 1];
    }
    slope[n - 1] *= spline_inverse_pivot[n - 1];
    for (uint i = n - 1; i-- > 0;)
    {
        slope[i] = (slope[i] - spline_upper[i] * slope[i + 1]) * spline_inverse_pivot[i];
    }
    std::vector<std::array<double, 4>> &coefficients = spline_coefficients[i_integrand];
    coefficients.resize(n - 1);
    for (uint i = 0; i + 1 < n; i++)
    {
        const double inverse_h = spline_inverse_h[i];
        coefficients[i] = {y[i], slope[i], (3.0 * m[i] - 2.0 * slope[i] - slope[i + 1]) * inverse_h,
                           (slope[i] + slope[i + 1] - 2.0 * m[i]) * inverse_h * inverse_h};
    }
}

double pylevin::iterate_pieces(double A, double B, uint col, uint i_integrand, uint smax, bool verbose, double x_turn,
                               const std::function<double(double, double, uint)> &integrate, const std::string &label,
                               const std::function<double(double)> &envelope)
{
    uint tid = current_thread;
    const uint p = precomp_index(i_integrand, tid);
    std::vector<double> &stored_bisection = bisection[p];
    const bool keep_weights = storing_weights(col) && !bisection_set;
    std::vector<std::vector<double>> piece_weights;
    std::vector<double> &last_weights = piece_weights_set[tid];
    auto integrate_full = [&](double left, double right)
    {
        last_weights.clear();
        return integrate(left, right, col);
    };
    auto store_bisection = [&](const std::vector<double> &edges)
    {
        for (double edge : edges)
        {
            stored_bisection.push_back(edge);
        }
        if (keep_weights)
        {
            weights_precomp[p] = std::move(piece_weights);
        }
    };
    constexpr double forced_split_error = 1e300;
    auto too_wide = [&](double left, double right)
    {
        const double floor = std::max(left, x_turn);
        return max_ratio > 1.0 && floor > 0.0 && right / max_ratio > floor;
    };
    auto error_estimate = [&](double left, double right, double I_full, double I_half)
    {
        if (too_wide(left, right))
        {
            return forced_split_error;
        }
        const double unresolved = unresolved_error(left, right, i_integrand, envelope);
        return pow(I_full - I_half, 2) + unresolved * unresolved;
    };
    std::vector<double> x_sub{A};
    x_sub.reserve(smax + 4);
    if (too_wide(A, B))
    {
        const double start = std::max(A, x_turn);
        const uint lead = (A < start) ? 1 : 0;
        if (lead)
        {
            x_sub.push_back(start);
        }
        const double log_ratio = std::log(B / start);
        uint n_geometric = static_cast<uint>(std::floor(log_ratio / std::log(max_ratio))) + 1;
        n_geometric = std::min(n_geometric, smax + 2 - lead);
        for (uint q = 1; q < n_geometric; q++)
        {
            x_sub.push_back(start * std::exp(log_ratio * q / n_geometric));
        }
    }
    else if (A == 0.0 && B > x_turn)
    {
        x_sub.push_back(x_turn);
    }
    x_sub.push_back(B);
    const uint pieces = static_cast<uint>(x_sub.size()) - 1;
    std::vector<double> approximations, error_estimates;
    approximations.reserve(smax + 3);
    error_estimates.reserve(smax + 3);
    double result = 0.0;
    for (uint piece = 0; piece < pieces; piece++)
    {
        const double I_full = integrate_full(x_sub[piece], x_sub[piece + 1]);
        if (keep_weights)
        {
            piece_weights.push_back(std::move(last_weights));
        }
        const double I_half = (pieces == 1) ? 0.0 : integrate(x_sub[piece], x_sub[piece + 1], col / 2);
        approximations.push_back(I_full);
        error_estimates.push_back(error_estimate(x_sub[piece], x_sub[piece + 1], I_full, I_half));
        result += I_full;
    }
    double previous = 0.0;
    uint sub = pieces;
    while (sub <= smax + 1)
    {
        if (abs(result - previous) <= std::max(tol_rel * abs(result), tol_abs) && (sqrt(accumulate(error_estimates.begin(), error_estimates.end(), 0.0)) <= std::max(tol_rel * abs(result), tol_abs)))
        {
            store_bisection(x_sub);
            return result;
        }
        previous = result;
        sub++;
        uint i = 1;
        while (true)
        {
            i = std::distance(error_estimates.begin(), std::max_element(error_estimates.begin(), error_estimates.end())) + 1;
            if (error_estimates[i - 1] < 0)
            {
#pragma omp atomic
                unconverged_integrals++;
                if (verbose)
                {
                    std::cerr << "subintervals too narrow for further bisection for integrand " << i_integrand << label << std::endl;
                }
                store_bisection(x_sub);
                return result;
            }
            if (x_sub[i] - x_sub[i - 1] > 0.0)
            {
                break;
            }
            error_estimates[i - 1] = -1.0;
        }
        const double middle = too_wide(x_sub[i - 1], x_sub[i])
                                  ? ((x_sub[i - 1] < x_turn) ? x_turn : std::sqrt(x_sub[i - 1] * x_sub[i]))
                                  : (x_sub[i - 1] + x_sub[i]) / 2.;
        x_sub.insert(x_sub.begin() + i, middle);
        double x_subim1_i = (x_sub[i - 1]);
        double x_subi_i = (x_sub[i]);
        double x_subip1_i = (x_sub[i + 1]);
        double old_approx = approximations[i - 1];
        double I_half = integrate(x_subim1_i, x_subi_i, col / 2);
        double I_full = integrate_full(x_subim1_i, x_subi_i);
        if (keep_weights)
        {
            std::swap(piece_weights[i - 1], last_weights);
        }
        approximations[i - 1] = I_full;
        error_estimates[i - 1] = error_estimate(x_subim1_i, x_subi_i, I_full, I_half);
        I_half = integrate(x_subi_i, x_subip1_i, col / 2);
        I_full = integrate_full(x_subi_i, x_subip1_i);
        if (keep_weights)
        {
            piece_weights.insert(piece_weights.begin() + i, std::move(last_weights));
        }
        approximations.insert(approximations.begin() + i, I_full);
        error_estimates.insert(error_estimates.begin() + i, error_estimate(x_subi_i, x_subip1_i, I_full, I_half));
        result = result - old_approx + approximations[i - 1] + I_full;
    }
#pragma omp atomic
    unconverged_integrals++;
    if (verbose)
    {
        std::cerr << "maximum number of bisections reached for integrand " << i_integrand << label << std::endl;
    }
    if (verbose)
    {
        std::cerr << "Convergence cannot be reached for the current settings for integrand " << i_integrand << " try to decrease the relative accuracy or increase the possible number of bisections or the number of collocation points." << std::endl;
    }
    store_bisection(x_sub);
    return result;
}

namespace
{
    double turning_point(double k, uint ell)
    {
        return (k > 0) ? (ell + 1.0) / k : std::numeric_limits<double>::max();
    }
    double bessel_envelope_J(double nu, double z)
    {
        if (z <= 0.0)
        {
            return (nu == 0.0) ? 1.0 : 0.0;
        }
        // the cap depends on the order only, which stays the same over the nodes of an integral
        thread_local double last_nu = -1.0, last_cap = 1.0;
        if (nu != last_nu)
        {
            last_nu = nu;
            last_cap = (nu < 1.0) ? 1.0 : 0.6748 * std::pow(nu, -1.0 / 3.0);
        }
        const double cap = last_cap;
        double value;
        if (z < nu)
        {
            const double t = z / nu;
            const double tanh_alpha = std::sqrt(1.0 - t * t);
            const double alpha = std::acosh(1.0 / t);
            value = std::exp(-nu * (alpha - tanh_alpha)) / std::sqrt(2.0 * M_PI * nu * tanh_alpha);
        }
        else
        {
            value = std::sqrt(2.0 / (M_PI * std::sqrt(z * z - nu * nu)));
        }
        return std::min(cap, value);
    }
    double bessel_envelope(bool spherical, uint ell, double z)
    {
        z = std::abs(z);
        if (!spherical)
        {
            return bessel_envelope_J(ell, z);
        }
        if (z <= 0.0)
        {
            return (ell == 0) ? 1.0 : 0.0;
        }
        return std::min(1.0, std::sqrt(M_PI / (2.0 * z)) * bessel_envelope_J(ell + 0.5, z));
    }
}

namespace
{
    void derivative_row(bool spherical, uint ell, uint order, double z, double &r0, double &r1)
    {
        if (order == 0)
        {
            r0 = 1.0;
            r1 = 0.0;
            return;
        }
        const double inv_z = 1.0 / z;
        if (order == 1)
        {
            r0 = ell * inv_z;
            r1 = -1.0;
            return;
        }
        r0 = ell * (ell - 1.0) * inv_z * inv_z - 1.0;
        r1 = (spherical ? 2.0 : 1.0) * inv_z;
    }
}

bool pylevin::derivative_spec(uint count, const double *k, const uint *ell, DerivSpec &spec) const
{
    if (!has_derivative)
    {
        return false;
    }
    const uint variable = thread_state[current_thread].variable;
    bool any = false;
    for (uint n = 0; n < count; n++)
    {
        spec.order[n] = derivative[n][variable];
        any = any || spec.order[n] > 0;
    }
    spec.count = count;
    spec.k = k;
    spec.ell = ell;
    return any;
}

void pylevin::derivative_coefficients(double x, const DerivSpec &spec, double *c) const
{
    const bool spherical = type % 2 == 0;
    double r[3][2];
    for (uint n = 0; n < spec.count; n++)
    {
        derivative_row(spherical, spec.ell[n], spec.order[n], spec.k[n] * x, r[n][0], r[n][1]);
    }
    for (uint i = 0; i < (1u << spec.count); i++)
    {
        double product = 1.0;
        for (uint n = 0; n < spec.count; n++)
        {
            product *= r[n][(raised_orders[spec.count - 1][i] >> n) & 1];
        }
        c[i] = product;
    }
}

double pylevin::derivative_value(double x, const DerivSpec &spec) const
{
    const bool spherical = type % 2 == 0;
    double product = 1.0;
    for (uint n = 0; n < spec.count; n++)
    {
        const uint ell = spec.ell[n];
        const double z = spec.k[n] * x;
        const double l = ell;
        double value;
        if (spec.order[n] == 0)
        {
            value = bessel(ell, z);
        }
        else if (spherical && spec.order[n] == 1)
        {
            value = (ell == 0) ? -bessel(1, z) : (l * bessel(ell - 1, z) - (l + 1.0) * bessel(ell + 1, z)) / (2.0 * l + 1.0);
        }
        else if (spherical)
        {
            value = -(2.0 * l * l + 2.0 * l - 1.0) / ((2.0 * l - 1.0) * (2.0 * l + 3.0)) * bessel(ell, z) + (l + 1.0) * (l + 2.0) / ((2.0 * l + 1.0) * (2.0 * l + 3.0)) * bessel(ell + 2, z);
            if (ell >= 2)
            {
                value += l * (l - 1.0) / ((2.0 * l - 1.0) * (2.0 * l + 1.0)) * bessel(ell - 2, z);
            }
        }
        else
        {
            auto J = [&](int nu)
            { return (nu >= 0) ? bessel(nu, z) : ((-nu) % 2 ? -bessel(-nu, z) : bessel(-nu, z)); };
            const int m = ell;
            value = (spec.order[n] == 1) ? (J(m - 1) - J(m + 1)) / 2.0 : (J(m - 2) - 2.0 * J(m) + J(m + 2)) / 4.0;
        }
        product *= value;
    }
    return product;
}

double pylevin::derivative_envelope(double x, const DerivSpec &spec) const
{
    const bool spherical = type % 2 == 0;
    double product = 1.0;
    for (uint n = 0; n < spec.count; n++)
    {
        const double z = std::abs(spec.k[n] * x);
        const double envelope = bessel_envelope(spherical, spec.ell[n], z);
        if (spec.order[n] == 0)
        {
            product *= envelope;
            continue;
        }
        if (z < 1e-100)
        {
            continue;
        }
        double r0, r1;
        derivative_row(spherical, spec.ell[n], spec.order[n], z, r0, r1);
        product *= std::min(1.0, envelope * (std::abs(r0) + std::abs(r1)));
    }
    return product;
}

double pylevin::iterate_single(double A, double B, uint col, uint i_integrand, double k, uint ell, uint smax, bool verbose)
{
    std::string label;
    if (verbose)
    {
        std::ostringstream stream;
        stream << " at k " << k << " and ell " << ell;
        label = stream.str();
    }
    DerivSpec spec;
    const bool deriv = derivative_spec(1, &k, &ell, spec);
    auto integrate = [&](double a, double b, uint c)
    { return integrate_single(a, b, c, i_integrand, k, ell); };
    auto envelope = [&](double x)
    { return deriv ? derivative_envelope(x, spec) : bessel_envelope(type % 2 == 0, ell, k * x); };
    // passed by reference: the lambdas exceed std::function's small buffer and would be copied to the heap
    return iterate_pieces(A, B, col, i_integrand, smax, verbose, turning_point(k, ell), std::cref(integrate), label, std::cref(envelope));
}

double pylevin::iterate_double(double A, double B, uint col, uint i_integrand, double k_1, double k_2, uint ell_1, uint ell_2, uint smax, bool verbose)
{
    std::string label;
    if (verbose)
    {
        std::ostringstream stream;
        stream << " at k_1 " << k_1 << " at k_2 " << k_2 << " and ell_1 " << ell_1 << " and ell_2 " << ell_2;
        label = stream.str();
    }
    const double k[2] = {k_1, k_2};
    const uint ell[2] = {ell_1, ell_2};
    DerivSpec spec;
    const bool deriv = derivative_spec(2, k, ell, spec);
    auto integrate = [&](double a, double b, uint c)
    { return integrate_double(a, b, c, i_integrand, k_1, k_2, ell_1, ell_2); };
    auto envelope = [&](double x)
    {
        if (deriv)
            return derivative_envelope(x, spec);
        return bessel_envelope(type % 2 == 0, ell_1, k_1 * x) * bessel_envelope(type % 2 == 0, ell_2, k_2 * x);
    };
    return iterate_pieces(A, B, col, i_integrand, smax, verbose, std::min(turning_point(k_1, ell_1), turning_point(k_2, ell_2)), std::cref(integrate), label,
                          std::cref(envelope));
}

double pylevin::iterate_triple(double A, double B, uint col, uint i_integrand, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3, uint smax, bool verbose)
{
    std::string label;
    if (verbose)
    {
        std::ostringstream stream;
        stream << " at k_1 " << k_1 << " at k_2 " << k_2 << " and ell_1 " << ell_1 << " and ell_2 " << ell_2;
        label = stream.str();
    }
    const double k[3] = {k_1, k_2, k_3};
    const uint ell[3] = {ell_1, ell_2, ell_3};
    DerivSpec spec;
    const bool deriv = derivative_spec(3, k, ell, spec);
    auto integrate = [&](double a, double b, uint c)
    { return integrate_triple(a, b, c, i_integrand, k_1, k_2, k_3, ell_1, ell_2, ell_3); };
    auto envelope = [&](double x)
    {
        if (deriv)
            return derivative_envelope(x, spec);
        const bool spherical = type % 2 == 0;
        return bessel_envelope(spherical, ell_1, k_1 * x) * bessel_envelope(spherical, ell_2, k_2 * x) * bessel_envelope(spherical, ell_3, k_3 * x);
    };
    return iterate_pieces(A, B, col, i_integrand, smax, verbose, std::min({turning_point(k_1, ell_1), turning_point(k_2, ell_2), turning_point(k_3, ell_3)}),
                          std::cref(integrate), label, std::cref(envelope));
}

double pylevin::levin_integrate_single_bessel(double x_min, double x_max, double k, uint ell, uint i_integrand)
{
    uint n_sub = maximum_number_subintervals;
    return iterate_single(x_min, x_max, n_col, i_integrand, k, ell, n_sub, speak_to_me);
}

double pylevin::levin_integrate_double_bessel(double x_min, double x_max, double k_1, double k_2, uint ell_1, uint ell_2, uint i_integrand)
{
    uint n_sub = maximum_number_subintervals;
    return iterate_double(x_min, x_max, n_col, i_integrand, k_1, k_2, ell_1, ell_2, n_sub, speak_to_me);
}

double pylevin::levin_integrate_triple_bessel(double x_min, double x_max, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3, uint i_integrand)
{
    uint n_sub = maximum_number_subintervals;
    return iterate_triple(x_min, x_max, n_col, i_integrand, k_1, k_2, k_3, ell_1, ell_2, ell_3, n_sub, speak_to_me);
}

void pylevin::allocate_variables_for_lse()
{
    weights_precomp.assign(bisection.size(), std::vector<std::vector<double>>());
    for (uint i = 0; i < bisection.size(); i++)
    {
        weights_precomp[i].assign(bisection[i].size() - 1, std::vector<double>());
    }
}

std::vector<uint> pylevin::prepare_call(uint count, const array_double &x_min, const array_double &x_max,
                                        const std::array<const array_double *, 3> &k, const std::array<const array_int *, 3> &ell,
                                        const pybind11::array_t<double> &result, const std::optional<array_int> &integrand,
                                        std::array<std::vector<uint>, 3> &orders, const std::optional<array_int> &derivative_in)
{
    static const char *const types[3] = {"0 or 1", "2 or 3", "4 or 5"};
    if (d != (2u << (count - 1)))
    {
        throw std::range_error(std::string("You have chosen the wrong integral type to call this function, must be either ") + types[count - 1]);
    }
    unconverged_integrals = 0;
    size_variables = x_max.size();
    bool sizes_match = x_min.size() == x_max.size();
    for (uint n = 0; n < count; n++)
    {
        sizes_match = sizes_match && k[n]->size() == x_max.size() && ell[n]->size() == x_max.size();
    }
    if (!sizes_match)
    {
        throw std::range_error("sizes of all arguments must match");
    }
    const std::string k_names[3] = {(count == 1) ? "k" : "k_1", "k_2", "k_3"};
    for (uint n = 0; n < count; n++)
    {
        orders[n] = bessel_orders(*ell[n]);
    }
    check_finite(x_min, "x_min");
    check_finite(x_max, "x_max");
    for (uint n = 0; n < count; n++)
    {
        check_finite(*k[n], k_names[n]);
    }
    check_bounds(x_min, x_max);
    if (type % 2 == 0)
    {
        check_non_negative(x_min, "x_min");
        check_non_negative(x_max, "x_max");
        for (uint n = 0; n < count; n++)
        {
            check_non_negative(*k[n], k_names[n]);
        }
    }
    std::array<std::vector<uint>, 3> derivative_new;
    bool any_derivative = false;
    if (derivative_in)
    {
        const array_int &dv = *derivative_in;
        const bool shape_ok = (dv.ndim() == 1 && count == 1 && dv.shape(0) == static_cast<ssize_t>(size_variables)) ||
                              (dv.ndim() == 2 && dv.shape(0) == static_cast<ssize_t>(size_variables) && dv.shape(1) == static_cast<ssize_t>(count));
        if (!shape_ok)
        {
            throw std::invalid_argument(count == 1 ? "derivative must have shape (M,), one order per integration variable"
                                                   : "derivative must have shape (M, " + std::to_string(count) + "), one order per variable and Bessel function");
        }
        for (uint n = 0; n < count; n++)
        {
            derivative_new[n].resize(size_variables);
            for (uint v = 0; v < size_variables; v++)
            {
                const std::int64_t value = dv.data()[static_cast<size_t>(v) * count + n];
                if (value < 0 || value > 2)
                {
                    throw std::range_error("derivative orders must be 0, 1 or 2");
                }
                derivative_new[n][v] = value;
                any_derivative = any_derivative || value > 0;
            }
        }
    }
    if (!any_derivative)
    {
        for (uint n = 0; n < 3; n++)
            derivative_new[n].clear();
    }
    std::vector<uint> integrand_of = integrand_indices(integrand);
    check_call(result);
    if (bisection_set && derivative_new != derivative)
    {
        throw std::invalid_argument("derivative must be the same as in the first call, whose subintervals and rules are stored; "
                                    "call set_levin or create a new instance for other integrals");
    }
    derivative = derivative_new;
    has_derivative = any_derivative;
    return integrand_of;
}

void pylevin::integrate_all(pybind11::array_t<double> &result, const std::vector<uint> &integrand_of,
                            const std::function<double(uint, uint)> &bisect,
                            const std::function<double(uint, uint, double, double)> &piece)
{
    const bool repeat = system_of_equations_set;
    const bool first = !repeat && !bisection_set;
    if (!repeat)
    {
        ensure_spline_coefficients();
        if (first)
        {
            bisection.assign(is_diagonal ? size_variables : static_cast<size_t>(n_integrand) * size_variables, std::vector<double>());
            if (store_first_call)
            {
                weights_precomp.assign(bisection.size(), std::vector<std::vector<double>>());
            }
        }
        else
        {
            allocate_variables_for_lse();
        }
    }
    call_counter++;
    share_pieces = !repeat && !is_diagonal && n_integrand > 1 && size_variables >= n_integrand;
    auto evaluate = [&](uint i_variable, uint i_integrand)
    {
        const uint tid = omp_get_thread_num();
        thread_state[tid].variable = i_variable;
        if (repeat)
        {
            return integrate_lse_set(i_integrand, tid);
        }
        current_thread = tid;
        thread_state[tid].integrand = i_integrand;
        if (first)
        {
            return bisect(i_variable, i_integrand);
        }
        const std::vector<double> &edges = bisection[precomp_index(i_integrand, tid)];
        double sum = 0.0;
        for (uint i_piece = 0; i_piece + 1 < edges.size(); i_piece++)
        {
            thread_state[tid].piece = i_piece;
            sum += piece(i_variable, i_integrand, edges[i_piece], edges[i_piece + 1]);
        }
        return sum;
    };
    if (is_diagonal)
    {
        auto out = result.mutable_unchecked<1>();
#pragma omp parallel for num_threads(N_thread_max) schedule(auto) if (size_variables >= N_thread_max)
        for (uint i_variable = 0; i_variable < size_variables; i_variable++)
        {
            out(i_variable) = evaluate(i_variable, integrand_of[i_variable]);
        }
    }
    else
    {
        auto out = result.mutable_unchecked<2>();
        if (size_variables < n_integrand)
        {
#pragma omp parallel for num_threads(N_thread_max) schedule(auto) if (n_integrand >= N_thread_max)
            for (uint i_integrand = 0; i_integrand < n_integrand; i_integrand++)
            {
                for (uint i_variable = 0; i_variable < size_variables; i_variable++)
                {
                    out(i_variable, i_integrand) = evaluate(i_variable, i_integrand);
                }
            }
        }
        else
        {
#pragma omp parallel for num_threads(N_thread_max) schedule(auto) if (size_variables >= N_thread_max)
            for (uint i_variable = 0; i_variable < size_variables; i_variable++)
            {
                for (uint i_integrand = 0; i_integrand < n_integrand; i_integrand++)
                {
                    out(i_variable, i_integrand) = evaluate(i_variable, i_integrand);
                }
            }
        }
    }
    share_pieces = false;
    if (first)
    {
        bisection_set = true;
    }
    if ((first && store_first_call) || (!first && !repeat))
    {
        build_grid_tables();
        system_of_equations_set = true;
    }
}

void pylevin::levin_integrate_bessel_single(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_in, const array_int &ell_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in, const std::optional<array_int> &derivative_in)
{
    std::array<std::vector<uint>, 3> ell;
    const std::vector<uint> integrand_of = prepare_call(1, x_min_in, x_max_in, {&k_in, nullptr, nullptr}, {&ell_in, nullptr, nullptr}, result, integrand_in, ell, derivative_in);
    const double *x_min = x_min_in.data(), *x_max = x_max_in.data(), *k = k_in.data();
    integrate_all(result, integrand_of, [&](uint v, uint i)
                  { return levin_integrate_single_bessel(x_min[v], x_max[v], k[v], ell[0][v], i); }, [&](uint v, uint i, double a, double b)
                  { return integrate_single(a, b, n_col, i, k[v], ell[0][v]); });
}

void pylevin::levin_integrate_bessel_double(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_1_in, const array_double &k_2_in, const array_int &ell_1_in, const array_int &ell_2_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in, const std::optional<array_int> &derivative_in)
{
    std::array<std::vector<uint>, 3> ell;
    const std::vector<uint> integrand_of = prepare_call(2, x_min_in, x_max_in, {&k_1_in, &k_2_in, nullptr}, {&ell_1_in, &ell_2_in, nullptr}, result, integrand_in, ell, derivative_in);
    const double *x_min = x_min_in.data(), *x_max = x_max_in.data(), *k_1 = k_1_in.data(), *k_2 = k_2_in.data();
    integrate_all(result, integrand_of, [&](uint v, uint i)
                  { return levin_integrate_double_bessel(x_min[v], x_max[v], k_1[v], k_2[v], ell[0][v], ell[1][v], i); }, [&](uint v, uint i, double a, double b)
                  { return integrate_double(a, b, n_col, i, k_1[v], k_2[v], ell[0][v], ell[1][v]); });
}

void pylevin::levin_integrate_bessel_triple(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_1_in, const array_double &k_2_in, const array_double &k_3_in, const array_int &ell_1_in, const array_int &ell_2_in, const array_int &ell_3_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in, const std::optional<array_int> &derivative_in)
{
    std::array<std::vector<uint>, 3> ell;
    const std::vector<uint> integrand_of = prepare_call(3, x_min_in, x_max_in, {&k_1_in, &k_2_in, &k_3_in}, {&ell_1_in, &ell_2_in, &ell_3_in}, result, integrand_in, ell, derivative_in);
    const double *x_min = x_min_in.data(), *x_max = x_max_in.data(), *k_1 = k_1_in.data(), *k_2 = k_2_in.data(), *k_3 = k_3_in.data();
    integrate_all(result, integrand_of, [&](uint v, uint i)
                  { return levin_integrate_triple_bessel(x_min[v], x_max[v], k_1[v], k_2[v], k_3[v], ell[0][v], ell[1][v], ell[2][v], i); }, [&](uint v, uint i, double a, double b)
                  { return integrate_triple(a, b, n_col, i, k_1[v], k_2[v], k_3[v], ell[0][v], ell[1][v], ell[2][v]); });
}
