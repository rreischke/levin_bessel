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
#include <gsl/gsl_matrix.h>
#include <gsl/gsl_vector.h>
#include <gsl/gsl_linalg.h>
#include <gsl/gsl_blas.h>
#include <gsl/gsl_permute_vector.h>
#include <gsl/gsl_sf_bessel.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <complex>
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
  struct alignas(64) ThreadState
  {
    uint segment = 0;
    uint variable = 0;
    uint piece = 0;
  };

  std::vector<double> x_integrand;
  std::vector<double> x_input;
  std::vector<double> spline_h, spline_inverse_h, spline_upper, spline_multiplier, spline_inverse_pivot;
  std::vector<ThreadState> thread_state;
  std::vector<bool> is_y_log;
  std::vector<std::vector<double>> bisection;
  std::vector<gsl_vector *> F_stacked_set, F_stacked_set_half;
  std::vector<gsl_vector *> ce_set, ce_set_half;
  std::vector<gsl_matrix *> matrix_G_set, matrix_G_set_half;
  std::vector<gsl_permutation *> P_set, P_set_half;
  std::vector<std::vector<double>> x_j_set, x_j_set_half;
  std::vector<std::vector<double>> A_mat_set;                                       // d*d per thread
  std::vector<std::vector<double>> basis_vals_set, basis_vals_half_set;             // cached collocation bases per thread
  std::vector<std::vector<double>> basis_prime_vals_set, basis_prime_vals_half_set; // cached collocation derivatives per thread
  std::vector<std::vector<double>> wA_set, wB_set;                                  // d per thread
  std::vector<std::vector<double>> piece_weights_set;                               // weights of the last full piece per thread (store_first_call)
  size_t dct_fft_size = 0;
  std::vector<std::complex<double>> dct_chirp, dct_kernel_fft;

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

  double bessel(uint ell, double z) const;
  bool sph_bessel_upward(uint ell, double z, double &j_ell, double &j_ell_plus_1) const;
  double w_component(double x, uint count, const double *k, const uint *ell, uint i) const;
  void fill_w(double x, uint count, const double *k, const uint *ell, double *w) const;
  template <typename AMatrix>
  void solve_LSE(double A, double B, uint col, uint i_integrand, const AMatrix &a_matrix);
  template <typename AMatrix>
  double integrate_levin(double A, double B, uint col, uint i_integrand, uint count, const double *k, const uint *ell, const AMatrix &a_matrix);
  std::vector<uint> prepare_call(uint count, const array_double &x_min, const array_double &x_max,
                                 const std::array<const array_double *, 3> &k, const std::array<const array_int *, 3> &ell,
                                 const pybind11::array_t<double> &result, const std::optional<array_int> &integrand,
                                 std::array<std::vector<uint>, 3> &orders);
  void integrate_all(pybind11::array_t<double> &result, const std::vector<uint> &integrand_of,
                     const std::function<double(uint, uint)> &bisect,
                     const std::function<double(uint, uint, double, double)> &piece);
  uint precomp_index(uint i_integrand, uint tid) const;
  void check_call(const pybind11::array_t<double> &result) const;
  bool is_non_oscillatory(double A, double B, double k_sum) const;
  double unresolved_error(double A, double B, uint i_integrand, const std::function<double(double)> &envelope);
  double smooth_integral(double A, double B, uint col, uint i_integrand, const std::function<double(double)> &w0, bool store);
  bool storing_weights(uint col) const;
  std::vector<double> &weights_target(uint i_integrand, uint tid);
  void store_levin_weights(double A, double B, uint i_integrand, const double *wA, const double *wB);
  void factor_spline_grid();
  void set_spline_coefficients(uint i_integrand, const std::vector<double> &y, std::vector<double> &m, std::vector<double> &slope);
  void build_grid_tables(bool fold_samples = true);
  void fold_spline_moments(const std::vector<SplineMoment> &moments, SampleWeights &row, std::vector<double> &g_y,
                           std::vector<double> &g_s, std::vector<double> &g_m) const;
  void ensure_spline_coefficients();
  uint segment_of(double x, uint guess) const;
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

  double integrate_lse_set(uint i_integrand);

  double iterate_single(double A, double B, uint col, uint i_integrand, double k, uint ell, uint smax, bool verbose);

  double iterate_double(double A, double B, uint col, uint i_integrand, double k_1, double k_2, uint ell_1, uint ell_2, uint smax, bool verbose);

  double iterate_triple(double A, double B, uint col, uint i_integrand, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3, uint smax, bool verbose);

  double levin_integrate_single_bessel(double x_min, double x_max, double k, uint ell, uint i_integrand);

  double levin_integrate_double_bessel(double x_min, double x_max, double k_1, double k_2, uint ell_1, uint ell_2, uint i_integrand);

  double levin_integrate_triple_bessel(double x_min, double x_max, double k_1, double k_2, double k_3, uint ell_1, uint ell_2, uint ell_3, uint i_integrand);

  void allocate_variables_for_lse();

  void levin_integrate_bessel_single(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_in, const array_int &ell_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in = std::nullopt);

  void levin_integrate_bessel_double(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_1_in, const array_double &k_2_in, const array_int &ell_1_in, const array_int &ell_2_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in = std::nullopt);

  void levin_integrate_bessel_triple(const array_double &x_min_in, const array_double &x_max_in, const array_double &k_1_in, const array_double &k_2_in, const array_double &k_3_in, const array_int &ell_1_in, const array_int &ell_2_in, const array_int &ell_3_in, pybind11::array_t<double> &result, const std::optional<array_int> &integrand_in = std::nullopt);
};

#endif
