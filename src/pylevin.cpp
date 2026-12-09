#include "pylevin.h"
#include <boost/math/special_functions/bessel.hpp>
#include <array>
#include <cstring>
#include <iterator>
#include <limits>

namespace
{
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

    void fft_radix2(std::vector<std::complex<double>> &values, bool inverse)
    {
        const size_t count = values.size();
        for (size_t i = 1, j = 0; i < count; ++i)
        {
            size_t bit = count >> 1;
            for (; j & bit; bit >>= 1)
            {
                j ^= bit;
            }
            j ^= bit;
            if (i < j)
            {
                std::swap(values[i], values[j]);
            }
        }

        for (size_t length = 2; length <= count; length <<= 1)
        {
            const double angle = (inverse ? 2.0 : -2.0) * M_PI / length;
            const std::complex<double> root(std::cos(angle), std::sin(angle));
            for (size_t first = 0; first < count; first += length)
            {
                std::complex<double> factor(1.0, 0.0);
                const size_t half = length / 2;
                for (size_t j = 0; j < half; ++j)
                {
                    const std::complex<double> even = values[first + j];
                    const std::complex<double> odd = values[first + j + half] * factor;
                    values[first + j] = even + odd;
                    values[first + j + half] = even - odd;
                    factor *= root;
                }
            }
            if (length == count)
            {
                break;
            }
        }

        if (inverse)
        {
            const double scale = 1.0 / count;
            for (std::complex<double> &value : values)
            {
                value *= scale;
            }
        }
    }

    void make_dct_plan(uint count, size_t &convolution_size,
                       std::vector<std::complex<double>> &chirp,
                       std::vector<std::complex<double>> &kernel_fft)
    {
        if (count < 2)
        {
            convolution_size = 0;
            chirp.clear();
            kernel_fft.clear();
            return;
        }
        const size_t transform_size = 2 * static_cast<size_t>(count - 1);
        size_t required_size = 2 * transform_size - 1;
        convolution_size = 1;
        while (convolution_size < required_size)
        {
            convolution_size <<= 1;
        }
        chirp.resize(transform_size);
        kernel_fft.assign(convolution_size, std::complex<double>(0.0, 0.0));
        for (size_t index = 0; index < transform_size; ++index)
        {
            const double phase = M_PI * static_cast<double>(index) * index / transform_size;
            chirp[index] = std::complex<double>(std::cos(phase), -std::sin(phase));
        }
        for (int offset = -static_cast<int>(transform_size - 1);
             offset <= static_cast<int>(transform_size - 1); ++offset)
        {
            const double phase = M_PI * static_cast<double>(offset) * offset / transform_size;
            const std::complex<double> value(std::cos(phase), std::sin(phase));
            const size_t index = (offset < 0)
                                     ? convolution_size - static_cast<size_t>(-offset)
                                     : static_cast<size_t>(offset);
            kernel_fft[index] = value;
        }
        fft_radix2(kernel_fft, false);
    }

    void chebyshev_coefficients_from_lobatto_values(
        const std::vector<double> &values, std::vector<double> &coefficients,
        size_t convolution_size, const std::vector<std::complex<double>> &chirp,
        const std::vector<std::complex<double>> &kernel_fft)
    {
        const uint count = static_cast<uint>(values.size());
        coefficients.assign(count, 0.0);
        if (count < 2)
        {
            if (count == 1)
            {
                coefficients[0] = values[0];
            }
            return;
        }

        const size_t degree = count - 1;
        if (count <= 32 || convolution_size == 0 || chirp.size() != 2 * degree ||
            kernel_fft.size() != convolution_size)
        {
            for (uint mode = 0; mode < count; ++mode)
            {
                double sum = 0.5 * values[0] +
                             0.5 * values[degree] * ((mode % 2 == 0) ? 1.0 : -1.0);
                for (uint node = 1; node < degree; ++node)
                {
                    sum += values[node] * std::cos(M_PI * mode * node / degree);
                }
                coefficients[mode] = (2.0 / degree) * sum *
                                     ((mode == 0 || mode == degree) ? 0.5 : 1.0);
            }
            return;
        }

        const size_t transform_size = 2 * degree;
        std::vector<std::complex<double>> work(convolution_size,
                                               std::complex<double>(0.0, 0.0));
        work[0] = values[0];
        work[degree] = values[degree] * chirp[degree];
        for (size_t node = 1; node < degree; ++node)
        {
            const std::complex<double> value = values[node] * chirp[node];
            work[node] = value;
            work[transform_size - node] = values[node] * chirp[transform_size - node];
        }

        fft_radix2(work, false);
        for (size_t index = 0; index < convolution_size; ++index)
        {
            work[index] *= kernel_fft[index];
        }
        fft_radix2(work, true);
        const double scale = 1.0 / degree;
        for (uint mode = 0; mode < count; ++mode)
        {
            const double endpoint_scale = (mode == 0 || mode == degree) ? 0.5 : 1.0;
            coefficients[mode] = (work[mode] * chirp[mode]).real() * scale * endpoint_scale;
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

    void solve_collocation(const gsl_matrix *LU, const gsl_permutation *P, const gsl_vector *F, gsl_vector *c)
    {
        if (gsl_linalg_LU_solve(LU, P, F, c) != GSL_SUCCESS)
        {
            gsl_vector_set_all(c, std::numeric_limits<double>::quiet_NaN());
        }
    }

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

pylevin::~pylevin()
{
    for (uint i_thread = 0; i_thread < N_thread_max; i_thread++)
    {
        if (F_stacked_set[i_thread])
            gsl_vector_free(F_stacked_set[i_thread]);
        if (F_stacked_set_half[i_thread])
            gsl_vector_free(F_stacked_set_half[i_thread]);
        if (ce_set[i_thread])
            gsl_vector_free(ce_set[i_thread]);
        if (ce_set_half[i_thread])
            gsl_vector_free(ce_set_half[i_thread]);
        if (matrix_G_set[i_thread])
            gsl_matrix_free(matrix_G_set[i_thread]);
        if (matrix_G_set_half[i_thread])
            gsl_matrix_free(matrix_G_set_half[i_thread]);
        if (P_set[i_thread])
            gsl_permutation_free(P_set[i_thread]);
        if (P_set_half[i_thread])
            gsl_permutation_free(P_set_half[i_thread]);
    }
}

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
    if (!matrix_G_set.empty())
    {
        for (uint i_thread = 0; i_thread < matrix_G_set.size(); i_thread++)
        {
            if (F_stacked_set[i_thread])
                gsl_vector_free(F_stacked_set[i_thread]);
            if (F_stacked_set_half[i_thread])
                gsl_vector_free(F_stacked_set_half[i_thread]);
            if (ce_set[i_thread])
                gsl_vector_free(ce_set[i_thread]);
            if (ce_set_half[i_thread])
                gsl_vector_free(ce_set_half[i_thread]);
            if (matrix_G_set[i_thread])
                gsl_matrix_free(matrix_G_set[i_thread]);
            if (matrix_G_set_half[i_thread])
                gsl_matrix_free(matrix_G_set_half[i_thread]);
            if (P_set[i_thread])
                gsl_permutation_free(P_set[i_thread]);
            if (P_set_half[i_thread])
                gsl_permutation_free(P_set_half[i_thread]);
        }
    }
    F_stacked_set.resize(N_thread_max);
    F_stacked_set_half.resize(N_thread_max);
    ce_set.resize(N_thread_max);
    ce_set_half.resize(N_thread_max);
    matrix_G_set.resize(N_thread_max);
    matrix_G_set_half.resize(N_thread_max);
    P_set.resize(N_thread_max);
    P_set_half.resize(N_thread_max);
    if (!x_j_set.empty())
    {
        x_j_set.clear();
        x_j_set_half.clear();
    }
    x_j_set.resize(N_thread_max, std::vector<double>(n_col));
    x_j_set_half.resize(N_thread_max, std::vector<double>(n_col / 2));
    smooth_q = interpolatory_weights(n_col);
    smooth_q_half = interpolatory_weights(n_col / 2);
    make_dct_plan(n_col, dct_fft_size, dct_chirp, dct_kernel_fft);
    A_mat_set.assign(N_thread_max, std::vector<double>(d * d));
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
        F_stacked_set[i_thread] = gsl_vector_alloc(d * n_col);
        F_stacked_set_half[i_thread] = gsl_vector_alloc(d * n_col / 2);
        ce_set[i_thread] = gsl_vector_alloc(d * n_col);
        ce_set_half[i_thread] = gsl_vector_alloc(d * n_col / 2);
        matrix_G_set[i_thread] = gsl_matrix_alloc(d * n_col, d * n_col);
        matrix_G_set_half[i_thread] = gsl_matrix_alloc(d * n_col / 2, d * n_col / 2);
        P_set[i_thread] = gsl_permutation_alloc(d * n_col);
        P_set_half[i_thread] = gsl_permutation_alloc(d * n_col / 2);
        gsl_vector_set_zero(F_stacked_set[i_thread]);
        gsl_vector_set_zero(F_stacked_set_half[i_thread]);
        setNodes_cheby(i_thread);
    }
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

// j_ell(z) and j_{ell+1}(z) by upward recurrence j_{n+1} = (2n + 1)/z j_n - j_{n-1} from j_0 and j_1, used (without
// super_accurate) for 2 <= ell <= 406 and z > ell + 1. There gsl_sf_bessel_jl takes its continued-fraction branch,
// whose number of steps grows with z (C_l integrals with k chi ~ 1e5 were ~25x slower at ell <= 406 than at
// ell >= 407, where gsl switches to Olver's uniform asymptotics), and which is inaccurate for 120 <~ ell <= 406 at
// large z (1e-5 in single-Bessel integrals, orders of magnitude in double-Bessel integrals with k_1 ~ k_2). For
// n < z the recurrence is in the oscillatory regime, where it is stable, and costs O(ell). Everywhere else (ell < 2,
// ell >= 407, z <= ell + 1) gsl is unchanged.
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

void pylevin::fill_w(double x, uint count, const double *k, const uint *ell, double *w) const
{
    double lower[3], upper[3];
    const bool upward = type % 2 == 0 && !super_accurate;
    for (uint n = 0; n < count; n++)
    {
        // one recurrence gives both orders; the ell + 1 order alone may fall outside its range (ell + 1 = 407)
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
        x = log(x);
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
    return is_y_log[i_integrand] ? exp(result) : result;
}

uint pylevin::segment_of(double x, uint guess) const
{
    if (x >= x_integrand[guess] && x < x_integrand[guess + 1])
    {
        return guess;
    }
    const uint upper = std::upper_bound(x_integrand.begin(), x_integrand.end(), x) - x_integrand.begin();
    return std::min<uint>(upper - 1, x_integrand.size() - 2);
}

template <typename AMatrix>
void pylevin::solve_LSE(double A, double B, uint col, uint i_integrand, const AMatrix &a_matrix)
{
    uint tid = omp_get_thread_num();
    gsl_matrix *matrix_G = (col == n_col) ? matrix_G_set[tid] : matrix_G_set_half[tid];
    gsl_matrix_set_zero(matrix_G);
    const double half_BA = (B - A) / 2.0;
    const std::vector<double> &x_j = (col == n_col) ? x_j_set[tid] : x_j_set_half[tid];
    gsl_vector *F_stacked = (col == n_col) ? F_stacked_set[tid] : F_stacked_set_half[tid];
    const std::vector<double> &basis_vals = (col == n_col) ? basis_vals_set[tid] : basis_vals_half_set[tid];
    const std::vector<double> &basis_prime_vals = (col == n_col) ? basis_prime_vals_set[tid] : basis_prime_vals_half_set[tid];
    std::vector<double> &A_mat = A_mat_set[tid];
    for (uint j = 0; j < col; j++)
    {
        const double x = map_y_to_x(x_j[j], A, B);
        gsl_vector_set(F_stacked, j, half_BA * inhomogeneity(x, i_integrand, tid));
        const uint basis_offset = j * col;
        for (uint i = 0; i < d; i++)
            for (uint q = 0; q < d; q++)
                A_mat[q * d + i] = a_matrix(q, i, x);
        for (uint i = 0; i < d; i++)
            for (uint q = 0; q < d; q++)
            {
                double A_qi = half_BA * A_mat[q * d + i];
                for (uint m = 0; m < col; m++)
                {
                    double LSE_coeff = A_qi * basis_vals[basis_offset + m];
                    if (q == i)
                        LSE_coeff += basis_prime_vals[basis_offset + m];
                    gsl_matrix_set(matrix_G, i * col + j, q * col + m, LSE_coeff);
                }
            }
    }
    int s;
    gsl_permutation *P = (col == n_col) ? P_set[tid] : P_set_half[tid];
    gsl_linalg_LU_decomp(matrix_G, P, &s);
    solve_collocation(matrix_G, P, F_stacked, (col == n_col) ? ce_set[tid] : ce_set_half[tid]);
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
    if (is_non_oscillatory(A, B, k_sum))
    {
        return smooth_integral(A, B, col, i_integrand, [&](double x)
                               { return w_component(x, count, k, ell, 0); }, storing_weights(col));
    }
    uint tid = omp_get_thread_num();
    double result = 0.0;
    solve_LSE(A, B, col, i_integrand, a_matrix);
    double *wA = wA_set[tid].data();
    double *wB = wB_set[tid].data();
    fill_w(A, count, k, ell, wA);
    fill_w(B, count, k, ell, wB);
    gsl_vector *ce = (col == n_col) ? ce_set[tid] : ce_set_half[tid];
    for (uint i = 0; i < d; i++)
    {
        double p_at_B = 0.0, p_at_A = 0.0;
        for (uint m = 0; m < col; m++)
        {
            double cm = gsl_vector_get(ce, i * col + m);
            p_at_B += cm;
            p_at_A += (m % 2 == 0) ? cm : -cm;
        }
        result += p_at_B * wB[i] - p_at_A * wA[i];
    }
    if (storing_weights(col))
    {
        store_levin_weights(A, B, i_integrand, wA, wB);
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

double pylevin::integrate_lse_set(uint i_integrand)
{
    uint tid = omp_get_thread_num();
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
    const uint tid = omp_get_thread_num();
    std::vector<double> values(n_col), coefficients;
    double envelope_integral = 0.0;
    for (uint j = 0; j < n_col; j++)
    {
        const double theta = M_PI * j / (n_col - 1);
        const double x = map_y_to_x(std::cos(theta), A, B);
        values[j] = inhomogeneity(x, i_integrand, tid);
        envelope_integral += std::sin(theta) * envelope(x);
    }
    envelope_integral *= (B - A) / 2.0 * M_PI / (n_col - 1);
    chebyshev_coefficients_from_lobatto_values(values, coefficients, dct_fft_size, dct_chirp, dct_kernel_fft);
    return 2.0 * (std::abs(coefficients[n_col - 1]) + std::abs(coefficients[n_col - 2])) * envelope_integral;
}

bool pylevin::is_non_oscillatory(double A, double B, double k_sum) const
{
    return A == 0.0 || (non_oscillatory > 0.0 && k_sum * (B - A) < non_oscillatory);
}

double pylevin::smooth_integral(double A, double B, uint col, uint i_integrand, const std::function<double(double)> &w0, bool store)
{
    const uint tid = omp_get_thread_num();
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
        const double weight = half_BA * q[j] * w0(x);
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

void pylevin::store_levin_weights(double A, double B, uint i_integrand, const double *wA, const double *wB)
{
    uint tid = omp_get_thread_num();
    gsl_vector *v = ce_set[tid];
    for (uint i = 0; i < d; i++)
    {
        for (uint m = 0; m < n_col; m++)
        {
            gsl_vector_set(v, i * n_col + m, wB[i] - ((m % 2 == 0) ? wA[i] : -wA[i]));
        }
    }
    gsl_blas_dtrsv(CblasUpper, CblasTrans, CblasNonUnit, matrix_G_set[tid], v);
    gsl_blas_dtrsv(CblasLower, CblasTrans, CblasUnit, matrix_G_set[tid], v);
    gsl_permute_vector_inverse(P_set[tid], v);
    const double half_BA = (B - A) / 2.0;
    std::vector<double> &weights = weights_target(i_integrand, tid);
    weights.resize(n_col);
    for (uint j = 0; j < n_col; j++)
    {
        weights[j] = half_BA * gsl_vector_get(v, j);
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
        std::vector<double> g_y(x_integrand.size()), g_s(x_integrand.size()), g_m(x_integrand.size() - 1);
#pragma omp for schedule(auto)
        for (uint p = 0; p < bisection.size(); p++)
        {
            fold_spline_moments(spline_moments[p], sample_weights[p], g_y, g_s, g_m);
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

void pylevin::fold_spline_moments(const std::vector<SplineMoment> &moments, SampleWeights &row, std::vector<double> &g_y,
                                  std::vector<double> &g_s, std::vector<double> &g_m) const
{
    const std::vector<double> &x = x_integrand;
    const std::vector<double> &h = spline_h;
    const std::vector<double> &inverse_h = spline_inverse_h;
    const uint n = x.size();
    row.weight.clear();
    if (moments.empty())
    {
        return;
    }
    std::fill(g_y.begin(), g_y.end(), 0.0);
    std::fill(g_s.begin(), g_s.end(), 0.0);
    std::fill(g_m.begin(), g_m.end(), 0.0);
    uint first = n, last = 0;
    for (const SplineMoment &entry : moments)
    {
        const uint i = entry.segment;
        const double ih = inverse_h[i];
        g_y[i] += entry.moment[0];
        g_s[i] += entry.moment[1] - 2.0 * ih * entry.moment[2] + ih * ih * entry.moment[3];
        g_s[i + 1] += -ih * entry.moment[2] + ih * ih * entry.moment[3];
        g_m[i] += 3.0 * ih * entry.moment[2] - 2.0 * ih * ih * entry.moment[3];
        first = std::min(first, i);
        last = std::max(last, i + 1);
    }
    g_s[0] *= spline_inverse_pivot[0];
    for (uint i = 1; i < n; i++)
    {
        g_s[i] = (g_s[i] - spline_upper[i - 1] * g_s[i - 1]) * spline_inverse_pivot[i];
    }
    for (uint i = n - 1; i-- > 0;)
    {
        g_s[i] -= spline_multiplier[i + 1] * g_s[i + 1];
    }
    const double start = x[2] - x[0];
    const double end = x[n - 1] - x[n - 3];
    g_m[0] += (h[0] + 2.0 * start) * h[1] / start * g_s[0];
    g_m[1] += h[0] * h[0] / start * g_s[0];
    for (uint i = 1; i + 1 < n; i++)
    {
        g_m[i - 1] += 3.0 * h[i] * g_s[i];
        g_m[i] += 3.0 * h[i - 1] * g_s[i];
    }
    g_m[n - 3] += h[n - 2] * h[n - 2] / end * g_s[n - 1];
    g_m[n - 2] += (2.0 * end + h[n - 2]) * h[n - 3] / end * g_s[n - 1];
    for (uint i = 0; i + 1 < n; i++)
    {
        g_y[i + 1] += inverse_h[i] * g_m[i];
        g_y[i] -= inverse_h[i] * g_m[i];
    }
    constexpr uint margin = 64;
    row.start = (first > margin) ? first - margin : 0;
    const uint stop = std::min(n, last + 1 + margin);
    row.weight.assign(g_y.begin() + row.start, g_y.begin() + stop);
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
    uint tid = omp_get_thread_num();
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
        if (abs(result - previous) <= GSL_MAX(tol_rel * abs(result), tol_abs) && (sqrt(accumulate(error_estimates.begin(), error_estimates.end(), 0.0)) <= GSL_MAX(tol_rel * abs(result), tol_abs)))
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
        const double cap = (nu < 1.0) ? 1.0 : 0.6748 * std::pow(nu, -1.0 / 3.0);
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

double pylevin::iterate_single(double A, double B, uint col, uint i_integrand, double k, uint ell, uint smax, bool verbose)
{
    std::ostringstream label;
    if (verbose)
    {
        label << " at k " << k << " and ell " << ell;
    }
    return iterate_pieces(A, B, col, i_integrand, smax, verbose, turning_point(k, ell), [&](double a, double b, uint c)
                          { return integrate_single(a, b, c, i_integrand, k, ell); }, label.str(), [&](double x)
                          { return bessel_envelope(type % 2 == 0, ell, k * x); });
}

double pylevin::iterate_double(double A, double B, uint col, uint i_integrand, double k_1, double k_2, uint ell_1, uint ell_2, uint smax, bool verbose)
{
    std::ostringstream label;
    if (verbose)
    {
        label << " at k_1 " << k_1 << " at k_2 " << k_2 << " and ell_1 " << ell_1 << " and ell_2 " << ell_2;
    }
    return iterate_pieces(A, B, col, i_integrand, smax, verbose, std::min(turning_point(k_1, ell_1), turning_point(k_2, ell_2)), [&](double a, double b, uint c)
                          { return integrate_double(a, b, c, i_integrand, k_1, k_2, ell_1, ell_2); }, label.str(), [&](double x)
                          { return bessel_envelope(type % 2 == 0, ell_1, k_1 * x) * bessel_envelope(type % 2 == 0, ell_2, k_2 * x); });
}

double pylevin::iterate_triple(double A, double B, uint col, uint i_integrand, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3, uint smax, bool verbose)
{
    std::ostringstream label;
    if (verbose)
    {
        label << " at k_1 " << k_1 << " at k_2 " << k_2 << " and ell_1 " << ell_1 << " and ell_2 " << ell_2;
    }
    return iterate_pieces(A, B, col, i_integrand, smax, verbose, std::min({turning_point(k_1, ell_1), turning_point(k_2, ell_2), turning_point(k_3, ell_3)}), [&](double a, double b, uint c)
                          { return integrate_triple(a, b, c, i_integrand, k_1, k_2, k_3, ell_1, ell_2, ell_3); }, label.str(), [&](double x)
                          { const bool spherical = type % 2 == 0;
                            return bessel_envelope(spherical, ell_1, k_1 * x) * bessel_envelope(spherical, ell_2, k_2 * x) * bessel_envelope(spherical, ell_3, k_3 * x); });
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
                                        std::array<std::vector<uint>, 3> &orders)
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
    std::vector<uint> integrand_of = integrand_indices(integrand);
    check_call(result);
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
    auto evaluate = [&](uint i_variable, uint i_integrand)
    {
        const uint tid = omp_get_thread_num();
        thread_state[tid].variable = i_variable;
        if (repeat)
        {
            return integrate_lse_set(i_integrand);
        }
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

void pylevin::levin_integrate_bessel_single(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_in, const array_int &ell_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in)
{
    std::array<std::vector<uint>, 3> ell;
    const std::vector<uint> integrand_of = prepare_call(1, x_min_in, x_max_in, {&k_in, nullptr, nullptr}, {&ell_in, nullptr, nullptr}, result, integrand_in, ell);
    const double *x_min = x_min_in.data(), *x_max = x_max_in.data(), *k = k_in.data();
    integrate_all(result, integrand_of, [&](uint v, uint i)
                  { return levin_integrate_single_bessel(x_min[v], x_max[v], k[v], ell[0][v], i); }, [&](uint v, uint i, double a, double b)
                  { return integrate_single(a, b, n_col, i, k[v], ell[0][v]); });
}

void pylevin::levin_integrate_bessel_double(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_1_in, const array_double &k_2_in, const array_int &ell_1_in, const array_int &ell_2_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in)
{
    std::array<std::vector<uint>, 3> ell;
    const std::vector<uint> integrand_of = prepare_call(2, x_min_in, x_max_in, {&k_1_in, &k_2_in, nullptr}, {&ell_1_in, &ell_2_in, nullptr}, result, integrand_in, ell);
    const double *x_min = x_min_in.data(), *x_max = x_max_in.data(), *k_1 = k_1_in.data(), *k_2 = k_2_in.data();
    integrate_all(result, integrand_of, [&](uint v, uint i)
                  { return levin_integrate_double_bessel(x_min[v], x_max[v], k_1[v], k_2[v], ell[0][v], ell[1][v], i); }, [&](uint v, uint i, double a, double b)
                  { return integrate_double(a, b, n_col, i, k_1[v], k_2[v], ell[0][v], ell[1][v]); });
}

void pylevin::levin_integrate_bessel_triple(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_1_in, const array_double &k_2_in, const array_double &k_3_in, const array_int &ell_1_in, const array_int &ell_2_in, const array_int &ell_3_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in)
{
    std::array<std::vector<uint>, 3> ell;
    const std::vector<uint> integrand_of = prepare_call(3, x_min_in, x_max_in, {&k_1_in, &k_2_in, &k_3_in}, {&ell_1_in, &ell_2_in, &ell_3_in}, result, integrand_in, ell);
    const double *x_min = x_min_in.data(), *x_max = x_max_in.data(), *k_1 = k_1_in.data(), *k_2 = k_2_in.data(), *k_3 = k_3_in.data();
    integrate_all(result, integrand_of, [&](uint v, uint i)
                  { return levin_integrate_triple_bessel(x_min[v], x_max[v], k_1[v], k_2[v], k_3[v], ell[0][v], ell[1][v], ell[2][v], i); }, [&](uint v, uint i, double a, double b)
                  { return integrate_triple(a, b, n_col, i, k_1[v], k_2[v], k_3[v], ell[0][v], ell[1][v], ell[2][v]); });
}
