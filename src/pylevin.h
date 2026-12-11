#ifndef PYLEVIN_H
#define PYLEVIN_H

#include <vector>
#include <array>
#include <optional>
#include <numeric>
#include <omp.h>
#include <string>
#include <iostream>
#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <gsl/gsl_sf_bessel.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <cstdint>
#include <functional>

class pylevin
{
public:
  using array_double = pybind11::array_t<double, pybind11::array::c_style | pybind11::array::forcecast>;
  using array_int = pybind11::array_t<std::int64_t, pybind11::array::c_style | pybind11::array::forcecast>;

private:
  struct SplineMoment
  {
    uint segment;
    double moment[4];
  };
  // what one subinterval of one variable costs independently of the integrand: the LU decomposition of the
  // collocation matrix, w at the ends, the stored rule (or the Bessel functions at the nodes of the smooth path) and
  // the integral of the envelope. All integrands of a variable bisect the same tree of subintervals, so in
  // non-diagonal mode the later integrands reuse them, with results identical to computing them anew.
  // the factorised collocation system of a subinterval. In nodal values y_i(x_j) the block (i, q) of the system is
  // delta_qi D + diag(half_BA A_qi(x_j)). When the components split in two halves (by one Bessel function) whose coupling
  // blocks are beta I and gamma I, eliminating the second half leaves S = beta gamma I - P_2 P_1 of half the size:
  // LU holds the LU of S (blocked), else the LU of the full system in Chebyshev coefficients.
  struct Factor
  {
    std::vector<double> LU, E; // E[(i d + q) col + j] = half_BA A_qi(x_j)
    std::vector<uint> permutation;
    bool regular = true, blocked = false;
    uint upper[4], lower[4]; // the components of the two halves, paired: the Bessel function raised in lower only
    double beta = 0.0, gamma = 0.0;
  };
  struct SharedPiece
  {
    double A, B;
    uint col; // max(uint): only the envelope integral is set
    bool smooth = false;
    bool has_lse = false, has_weights = false, has_envelope = false;
    std::vector<double> weights, w0;
    std::vector<double> adjoint; // v of the subinterval, whose integral is v . F
    double envelope_integral = 0.0;
  };
  struct alignas(64) ThreadState
  {
    uint segment = 0;
    uint variable = 0;
    uint integrand = 0; // the integrand of the variable, set in the calls that solve systems
    uint piece = 0;
    // shared pieces of the variable shared_variable in the call shared_call
    std::vector<SharedPiece> shared;
    uint shared_used = 0, shared_hint = 0;
    uint64_t shared_call = 0;
    uint shared_variable = 0;
    std::vector<double> w0; // Bessel functions at the nodes of the smooth path
    // w at the ends of the subintervals of the variable w_variable in the call w_call (endpoint_w)
    std::vector<double> w_x, w_values;
    uint64_t w_call = 0;
    uint w_variable = 0;
  };
  bool share_pieces = false;
  uint64_t call_counter = 0;
  SharedPiece *shared_piece(double A, double B, uint col);

  std::vector<double> x_integrand;
  std::vector<double> x_input;
  std::vector<double> spline_h, spline_inverse_h, spline_upper, spline_multiplier, spline_inverse_pivot;
  std::vector<ThreadState> thread_state;
  std::vector<bool> is_y_log;
  std::vector<std::vector<double>> bisection;
  // the collocation system of one size (n_col or n_col / 2) on one thread: G (row-major) is LU-decomposed in place,
  // with partial pivoting (row i of the LU is row permutation[i] of G); F holds d * col components, of which calls
  // without derivatives set only the first col and rely on the others being zero
  struct Collocation
  {
    Factor factor;
    std::vector<double> F, ce, work;
  };
  std::vector<Collocation> lse_set, lse_set_half;
  Collocation &collocation(uint col, uint tid) { return (col == n_col) ? lse_set[tid] : lse_set_half[tid]; }
  // differentiation matrix at the collocation nodes (row major), its square, and the interpolation weights at y = 1, -1
  struct NodalTables
  {
    std::vector<double> D, D2, end_B, end_A;
  };
  NodalTables nodal_tables, nodal_tables_half;
  const NodalTables &nodal(uint col) const { return (col == n_col) ? nodal_tables : nodal_tables_half; }
  static NodalTables make_nodal_tables(const std::vector<double> &y);
  bool split_collocation(Factor &factor, uint col, const double *k) const;
  void solve_collocation_transposed(const Factor &factor, uint col, const double *wA, const double *wB, double *v, double *work) const;
  std::vector<std::vector<double>> x_j_set, x_j_set_half;
  std::vector<std::vector<double>> basis_vals_set, basis_vals_half_set;             // cached collocation bases per thread
  std::vector<std::vector<double>> basis_prime_vals_set, basis_prime_vals_half_set; // cached collocation derivatives per thread
  std::vector<std::vector<double>> wA_set, wB_set;                                  // d per thread
  std::vector<std::vector<double>> piece_weights_set;                               // weights of the last full piece per thread (store_first_call)
  // unresolved_error: Chebyshev-Lobatto nodes cos(theta_j), sin(theta_j), and the weights of the last two Chebyshev
  // coefficients, the only ones it uses
  std::vector<double> lobatto_cos, lobatto_sin, last_coefficient, second_last_coefficient;

  bool is_diagonal = false;
  bool is_x_log = false;
  bool speak_to_me = false;
  uint d, n_integrand, N_thread_max;
  bool system_of_equations_set = false;
  bool bisection_set = false;
  bool store_first_call = true;
  uint unconverged_integrals = 0;
  uint size_variables = 0;
  uint n_col = 8;
  uint type = 0;
  bool super_accurate = false;

  double tol_rel = 1e-3;
  double tol_abs = 0.0;
  uint maximum_number_subintervals = 32;
  double max_ratio = 5.0;
  double non_oscillatory = 0.5;
  std::vector<double> smooth_q, smooth_q_half;
  std::vector<std::vector<std::vector<double>>> weights_precomp;
  std::vector<std::vector<std::array<double, 4>>> spline_coefficients;
  std::vector<std::vector<SplineMoment>> spline_moments;
  struct GridNode
  {
    uint segment;
    double t;
    double weight;
  };
  std::vector<std::vector<GridNode>> grid_nodes;
  std::vector<std::vector<double>> spline_samples;
  struct SampleWeights
  {
    uint start = 0;
    std::vector<double> weight;
  };
  std::vector<SampleWeights> sample_weights;
  bool spline_coefficients_stale = false;

  // derivative orders of the Bessel functions, per leg and variable (j_ell^(d)(k x), d/dz of the argument z = k x),
  // set by the integration call; has_derivative is false if none was given or all are zero
  std::array<std::vector<uint>, 3> derivative;
  bool has_derivative = false;
  struct DerivSpec
  {
    uint count;
    const double *k;
    const uint *ell;
    uint order[3];
  };
  bool derivative_spec(uint count, const double *k, const uint *ell, DerivSpec &spec) const;
  void derivative_coefficients(double x, const DerivSpec &spec, double *c) const;
  double derivative_value(double x, const DerivSpec &spec) const;
  double derivative_envelope(double x, const DerivSpec &spec) const;
  void endpoint_w(double x, uint count, const double *k, const uint *ell, double *w, uint tid);
  double bessel(uint ell, double z) const;
  bool sph_bessel_upward(uint ell, double z, double &j_ell, double &j_ell_plus_1) const;
  double w_component(double x, uint count, const double *k, const uint *ell, uint i) const;
  void fill_w(double x, uint count, const double *k, const uint *ell, double *w) const;
  template <typename AMatrix>
  void factor_LSE(double A, double B, uint col, uint i_integrand, const double *k, const AMatrix &a_matrix, const DerivSpec *spec = nullptr);
  template <typename AMatrix>
  double integrate_levin(double A, double B, uint col, uint i_integrand, uint count, const double *k, const uint *ell, const AMatrix &a_matrix);
  std::vector<uint> prepare_call(uint count, const array_double &x_min, const array_double &x_max,
                                 const std::array<const array_double *, 3> &k, const std::array<const array_int *, 3> &ell,
                                 const pybind11::array_t<double> &result, const std::optional<array_int> &integrand,
                                 std::array<std::vector<uint>, 3> &orders, const std::optional<array_int> &derivative_in);
  void integrate_all(pybind11::array_t<double> &result, const std::vector<uint> &integrand_of,
                     const std::function<double(uint, uint)> &bisect,
                     const std::function<double(uint, uint, double, double)> &piece);
  uint precomp_index(uint i_integrand, uint tid) const;
  void check_call(const pybind11::array_t<double> &result) const;
  bool is_non_oscillatory(double A, double B, double k_sum) const;
  double unresolved_error(double A, double B, uint i_integrand, const std::function<double(double)> &envelope);
  double smooth_integral(double A, double B, uint col, uint i_integrand, const double *w0, bool store);
  void fill_F(double A, double B, uint col, uint i_integrand, const DerivSpec *spec);
  void set_F(double *F_stacked, uint j, uint col, double half_BA, double x, uint i_integrand, uint tid, const DerivSpec *spec);
  bool storing_weights(uint col) const;
  std::vector<double> &weights_target(uint i_integrand, uint tid);
  void store_levin_weights(double A, double B, uint i_integrand, const double *v, const DerivSpec *spec = nullptr);
  void factor_spline_grid();
  void set_spline_coefficients(uint i_integrand, const std::vector<double> &y, std::vector<double> &m, std::vector<double> &slope);
  void build_grid_tables(bool fold_samples = true);
  static constexpr uint fold_block = 8;
  void fold_spline_moments(const std::vector<SplineMoment> *const *moments, SampleWeights *const *rows, uint count,
                           std::vector<double> &g_y, std::vector<double> &g_s, std::vector<double> &g_m) const;
  void ensure_spline_coefficients();
  uint segment_of(double x, uint guess) const;
  void find_uniform_grid();
  bool uniform_grid = false;
  double grid_inverse_h = 0.0;
  std::vector<uint> integrand_indices(const std::optional<array_int> &integrand) const;
  double iterate_pieces(double A, double B, uint col, uint i_integrand, uint smax, bool verbose, double x_turn,
                        const std::function<double(double, double, uint)> &integrate, const std::string &label,
                        const std::function<double(double)> &envelope);

public:
  pylevin(uint type_in, const array_double &x, const array_double &integrand, bool logx, bool logy, uint nthread, bool diagonal = false);

  ~pylevin();

  uint get_unconverged_integrals() const { return unconverged_integrals; }
  bool is_verbose() const { return speak_to_me; }

  void init_splines(const array_double &x_in, const array_double &integrand_in, bool logx, bool logy);

  void set_levin(uint n_col_in, uint maximum_number_bisections_in, double relative_accuracy_in, bool super_accurate_in, bool verbose, double tol_abs_in, double max_ratio_in = 5.0, double non_oscillatory_in = 0.5, bool store_first_call_in = true);

  void update_integrand(const array_double &x, const array_double &integrand, bool logx, bool logy);

  array_double get_integrand(const array_double &x_in);

  pybind11::tuple get_quadrature();

  double A_matrix_single(uint i, uint j, double x, double k, uint ell);

  double A_matrix_double(uint i, uint j, double x, double k_1, double k_2, uint ell_1, uint ell_2);

  double A_matrix_triple(uint i, uint j, double x, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3);

  void setNodes_cheby(uint i);

  double map_y_to_x(double y, double A, double B);

  double inhomogeneity(double x, uint i_integrand, uint tid);

  double integrate_single(double A, double B, uint col, uint i_integrand, double k, uint ell);

  double integrate_double(double A, double B, uint col, uint i_integrand, double k_1, double k_2, uint ell_1, uint ell_2);

  double integrate_triple(double A, double B, uint col, uint i_integrand, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3);

  double integrate_lse_set(uint i_integrand, uint tid);

  double iterate_single(double A, double B, uint col, uint i_integrand, double k, uint ell, uint smax, bool verbose);

  double iterate_double(double A, double B, uint col, uint i_integrand, double k_1, double k_2, uint ell_1, uint ell_2, uint smax, bool verbose);

  double iterate_triple(double A, double B, uint col, uint i_integrand, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3, uint smax, bool verbose);

  double levin_integrate_single_bessel(double x_min, double x_max, double k, uint ell, uint i_integrand);

  double levin_integrate_double_bessel(double x_min, double x_max, double k_1, double k_2, uint ell_1, uint ell_2, uint i_integrand);

  double levin_integrate_triple_bessel(double x_min, double x_max, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3, uint i_integrand);

  void allocate_variables_for_lse();

  void levin_integrate_bessel_single(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_in, const array_int &ell_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in = std::nullopt, const std::optional<array_int> &derivative_in = std::nullopt);

  void levin_integrate_bessel_double(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_1_in, const array_double &k_2_in, const array_int &ell_1_in, const array_int &ell_2_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in = std::nullopt, const std::optional<array_int> &derivative_in = std::nullopt);

  void levin_integrate_bessel_triple(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_1_in, const array_double &k_2_in, const array_double &k_3_in, const array_int &ell_1_in, const array_int &ell_2_in, const array_int &ell_3_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in = std::nullopt, const std::optional<array_int> &derivative_in = std::nullopt);
};

#endif
