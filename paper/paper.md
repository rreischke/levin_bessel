---
  title: 'pylevin: efficient numerical integration of integrals containing up to three Bessel functions'
  tags:
    - Python
    - numerical integration
    - oscillatory functions
  authors:
    - name: Robert Reischke
      affiliation: 1
      orcid: 0000-0001-5404-8753
      corresponding: true
  
  affiliations:
    - name: Argelander Institut fuer Astronomie, Germany
      index: 1


  date: 24 February 2025
  bibliography: paper.bib
---

# Summary
Bessel functions naturally occur in physical systems with some degree of rotational symmetry. Theoretical predictions of observables, therefore, often involve integrals over those functions that are not solvable analytically and have to be treated numerically instead. However, standard integration techniques such as quadrature generally fail to solve these integrals efficiently and reliably due to the rapid oscillations of the Bessel functions. Providing general tools to compute these types of integrals quickly is therefore paramount. `pylevin` can calculate the following types of frequently encountered integrals

$$
I_{\ell_1\ell_2\ell_3}(k_1,k_2,k_3) = \int_{a}^{b} \mathrm{d}x\,f(x) \prod_{i=1}^N \mathcal{J}_{\ell_i}(k_ix)\,,\quad N= 1,2,3\,,
$$

where $\mathcal{J}_\ell(x)$ denotes a spherical or cylindrical Bessel function of order $\ell$ and $f(x)$ can be any non-oscillatory function, i.e., with frequencies much lower than the one of the product of Bessel functions.

# Statement of need
Typical approaches for numerically estimating integrals over highly oscillatory integrands are based on Fast Fourier Transforms (FFTLog) [@schoneberg_2018;@grasshorn_2018;@fang_2020] and asymptotic expansions [@levin_1996;@iserles_efficient_2005]. In `pylevin`, we implement one of the former methods, specifically, the adaptive Levin collocation [@levin_1996;@chen_2022;@leonard_2023]. Extending and improving the work done in @zieser_2016, `pylevin` can solve integrals of the type $I_{\ell_1\ell_2\ell_3}(k_1,k_2,k_3)$ (see summary). 

 The main code is implemented in `C++` and wrapped into `python` using `pybind`. Due to the way `pylevin` implements Levin's method, it makes extensive use of precomputed quantities, allowing the function $f(x)$ to be updated and making successive calls to the integration routine an order of magnitude faster than the first. An aspect that is particularly important for situations where the same type of integral needs to be evaluated many times for slightly different $f(x)$. This is, for example, the case in inference when running Markov Chain Monte-Carlo.

In contrast to other implementations of highly oscillatory integrals, `pylevin` is very flexible: it is not hardcoded or tailored to a particular application, and it is entirely agnostic to the integrand. Furthermore, it implements integrals over three Bessel functions for the first time. These are, for example, required in many cosmological applications for higher-order statistics. Due to its implementation in a statically typed compiled language, it is also swift, while making use of the convenience and widespread use of `python` via `pybind`. 



# Examples
The way `pylevin` works is that one first defines an integrand, $f(x)$, the integral type (spherical or cylindrical Bessel functions and $N$), and whether the interpolation of the integrand should be carried out logarithmically.

```python
x = np.geomspace(1e-5,100,100)
f_of_x = x**3 + (x**2 + x)
integral_type = 0 
number_omp_threads = 1 
interploate_logx = True
interploate_logy = True
lp_single = levin.pylevin(integral_type,
                          x,
                          f_of_x[:, None],
                          logx,
                          logy,
                          number_omp_threads)
```

Note that the broadcasting of `f_of_x` is required, as one can, in principle, pass many different integrands at the same time, and the code always expects this dimension. We can then define the values $k$ and $\ell$ at which we want to evaluate the integral, which are all one-dimensional arrays of the same shape. Additionally, we also have to allocate the memory for the result, which is stored in-place:

```python
k = np.geomspace(1e-3,1e4,1000)
ell = (5*np.ones_like(k)).astype(int) 
result_levin = np.zeros((len(k), 1)) 
lp_single.levin_integrate_bessel_single(x[0]*np.ones_like(k),
                                        x[-1]*np.ones_like(k),
                                        k,
                                        ell,
                                        False,
                                        result_levin)
```

If we had passed more integrands before, the results must have the corresponding shape in the second dimension. For more detailed examples, we refer to the example notebook on GitHub and to the API.

 We now demonstrate the performance of `pylevin` on a single core on an Apple M3 and compare it to `scipy.integrate.quad`, an adaptive quadrature. The relative accuracy required for both methods is set to $10^{-3}$.
We use the following two integrals as an example:

$$
I_2 = \;\int_{10^{-5}}^{100} \mathrm{d}x \;(x^3 + x^2 + x)j_{10}(kx)j_5(kx)\;, 
$$
$$
I_3 = \;\int_{10^{-5}}^{100} \mathrm{d}x \;(x^3 + x^2 + x)j_{10}(kx)j_5(kx)j_{15}(kx)\;,
$$

The result of $I_2$ is shown on the left and for $I_3$ on the right in \autoref{fig:figure1}. In order for the quadrature to converge over an extended $k$-range, the number of maximum sub-intervals was increased to $10^3$ ($2\times 10^3$) for $I_2$ ($I_3$). The grey-shaded area indicates where the quadrature fails to reach convergence even after this change. 
It is therefore clear that `pylevin` is more accurate and around three to four orders of magnitude faster than standard integration routines. 

![Speed and accuracy comparison of `pylevin` (shown in dashed red) against a standard adaptive quadrature (shown in solid blue). The runtime for the two methods is given in the legend. For adaptive quadrature, the maximum number of subintervals was set to 1000 (the default is 50). The grey shaded region indicates when the quadrature starts to fail. The bottom panel shows the relative difference between the two methods.   **Left**: Result of the integral $I_2$. **Right**: Result of the integral $I_3$. \label{fig:figure1}](paper_plot_joss.pdf)


# Comparison with various codes
In addition to the benchmark, `pylevin` is compared with more specialised codes that mostly solve integrals over single Bessel functions. All computing times presented here are averages over several runs. The comparison was conducted on an M3 processor with 8 cores (4 performance cores).

## `hankel`
We compute the following Hankel transformation using `pylevin` and Ogata's method (@ogata_2005), as implemented in the `hankel` package (@murray_2019).

$$
\mathrm{integral}(k) = \int_0^\infty\frac{x^2}{x^2+1}J_0(kx)\;\mathrm{d}x\;,
$$

for 500 values of $k$ logarithmically-spaced between 1 and $10^4$. The result is depicted on the left side of \autoref{fig:figure2}. It can be seen that both methods agree very well and are roughly equally fast. While the Hankel transformation formally extends from 0 to infinity, $ a = 10^{-5}$ and $b = 10^8$ were used for `pylevin`. This choice of course depends on the specific integrand. 

## `hankl`
Here, we follow the cosmology example provided in the `hankl` documentation (@karamanis_2021) to compute the monopole of the galaxy power spectrum:

$$
\xi_0(s) =\int_0^\infty\left(b^2+fb/3 +f^2/5\right)P_\mathrm{lin}(k)J_0(ks) k^2\;\mathrm{d}k\;,
$$

where $b$ is the galaxy bias, $f$ the logarithmic growth rate, and $P_\mathrm{lin}(k)$ is the linear matter power spectrum, which is calculated using `camb` (@lewis_cosmological_2002) at six redshifts. Since `hankl` is FFT-based, it requires $k$ to be discretised; the FFT-dual will then be calculated at the inverse grid points. For this comparison, we use $2^{10}$ logarithmically-spaced points between $k=10^{-4}$ and $k = 1$ for the transformation to converge. For `pylevin`, the number of points where the transformation is evaluated is arbitrary. Here we use 100 points, which is more than enough to resolve all features in $\xi_0$.
The results are shown on the right of \autoref{fig:figure2}, and good agreement is observed between the two methods, with `hankl` roughly twice as fast as `pylevin`. 

![Comparison of `pylevin` with two methods to calculate a Hankel transformation. Dashed red is `pylevin` while solid blue is the alternative method. **Left**: Integral$(k)$ evaluated with the Ogata method using the `hankel` package. **Right**: Integral for the galaxy power spectrum monopole evaluated using the **hankl** package. Different lines refer to different redshifts.  \label{fig:figure2}](paper_plot_2_joss.pdf)


## pyfftlog

For `pyfftlog` (@hamilton_2000), we use the following transformation:

$$
\mathrm{FT}(k) = \int_0^\infty r^{5}\mathrm{e}^{-r^2/2}J_4(kr)\;\mathrm{d}r\;.
$$

For `pyfftlog`, $2^8$ logarithmically-spaced points between $10^{-4}$ and $10^4$ for $r$ and hence also for $k$. `pylevin` is evaluated for the same number of points; this value could, however, be reduced due to the featureless transformation, thus increasing the speed. In the left panel of \autoref{fig:figure3}, the result of this exercise is shown. Good agreement between the two methods is found, with both taking the same amount of time. The large relative error at large values of $k$ is due to the small value of the integral, and hence purely numerical noise.

## pyCCL

Here, we compare the implementation of the non-Limber projection for the angular power spectrum:

$$
C_\ell = \frac{2}{\pi}\int\mathrm{d}{\chi_1} W(\chi_1)\int\mathrm{d}{\chi_2} W(\chi_2)\int k^2\mathrm{d}k\;  P_{\mathrm{m}}(k, \chi_1,\chi_2)
j_{\ell}(k\chi_1)j_{\ell}(k\chi_2) \;,
$$

for $W$, we assume a Gaussian shell in redshift with width $\sigma_z = 0.01$ centred at $z = 0.6$, $\chi(z)$ is the comoving distance. The matter power spectrum, $P_{\mathrm{m}}$, is again calculated with `camb`. The results from `pylevin` are compared to `CCL` (@chisari_core_2019), which implements an FFTLog algorithm [@fang_2020;@leonard_2023]. This implementation first solves the two integrals over $\chi_{1,2}$ using FFTLog and then carries out the remaining integral over $k$ and assumes that the $k$ and $\chi_{1,2}$ dependence in the matter power spectrum is separable. To be consistent, we follow the same approach: we first integrate the $\chi_{1,2}$ using `pylevin`, then calculate the remaining $k$ integration using the composite Simpson's rule implemented in `scipy`. The right side of \autoref{fig:figure3} shows that the two methods agree very well with each other and that the method implemented in `CCL` is about a factor of 2 faster. If the power spectrum, however, were not separable on small $k$, as it can be the case in modified gravity scenarios, the `CCL` method would need to split the integral up into sub-intervals where the separability holds, slowing down the computation by a factor equal to the number of sub-intervals. This assumption is not done in `pylevin`. 




![Comparison of `pylevin` with two other methods, the colour scheme is the same as in \autoref{fig:figure2}. **Left**: Transformation defined in $\mathrm{FT}(k)$ with the `pyfftlog` package. **Right**: angular power spectra, $C(\ell)$ computed with `pyCCL`. We show the relative difference between the two methods in the lower panel.  \label{fig:figure3}](paper_plot_3_joss.pdf)

# Repeated calls in inference

In a likelihood analysis, the same integrals are evaluated for many integrands $f(x)$ that differ only slightly. After the first call, `pylevin` stores every integral as a quadrature rule, $I = \sum_j w_j f(x_j)$, on the nodes of its final subintervals. `update_integrand` then replaces $f(x)$, and later calls only apply the stored rules. Because $f$ enters through a cubic spline on fixed samples, these rules can also be exported (`get_quadrature`) and contracted with the spline into a single matrix $W$, so that the integrals become $I = W\boldsymbol{f}$ for the samples $\boldsymbol{f}$ of the integrand. Being a matrix product, this form can be evaluated on a GPU and differentiated with `jax`. We demonstrate this with the multipoles of the galaxy correlation function in redshift space (`tutorial/levin_colab_cosmology_chain.ipynb`),

$$
\xi_\ell(s, z) = \frac{\mathrm{i}^\ell}{2\pi^2}\int_{k_\mathrm{min}}^{k_\mathrm{max}}\mathrm{d}k\, k^2 P_\ell(k, z)\, j_\ell(ks)\,,\quad P_\ell(k, z) = c_\ell(b, f)\,P_\mathrm{lin}(k, z)\,,
$$

with the Kaiser coefficients $c_0 = b^2 + 2bf/3 + f^2/5$, $c_2 = 4bf/3 + 4f^2/7$ and $c_4 = 8f^2/35$, and the linear bias $b = 2$.

**Settings.** $P_\mathrm{lin}$ is the @eisenstein_1998 power spectrum with baryon wiggles from `CCL`, for $\Omega_\mathrm{c} = 0.27$, $\Omega_\mathrm{b} = 0.045$, $h = 0.67$, $\sigma_8 = 0.81$ and $n_\mathrm{s} = 0.96$. We compute $\ell = 0, 2, 4$ at six redshifts (scale factors evenly spaced between 1 and 0.4, i.e. $0 \le z \le 1.5$) and 80 separations evenly spaced between 0.2 and 300 Mpc: 18 integrands and 1440 integrals. The integrands $k^2P_\ell$ are sampled at $2^8$ logarithmically spaced wavenumbers between $10^{-4}$ and $10\,\mathrm{Mpc}^{-1}$, which are also the integration limits, and interpolated in $\log k$ and linearly in $y$. `pylevin` runs in diagonal mode (each integral uses its own integrand) with 32 collocation points per subinterval, a relative accuracy of $10^{-3}$, at most 32 bisections, `boost` Bessel functions and the default safeguards (`max_ratio` = 5, `non_oscillatory` = 0.5). With 32 instead of the default 8 collocation points, the rules of the fiducial cosmology stay accurate to $3\times 10^{-3}$ across the parameter range below (8 points: $8\times10^{-3}$) at the same cost of a repeated call. For `hankl`, the power spectra are evaluated at $2^{10}$ logarithmically spaced wavenumbers over the same range. The reference is the trapezoidal rule on $2\times 10^5$ logarithmically spaced wavenumbers at $z = 0$. Accuracy is quoted as $\max|s^2(\xi_\ell - \xi_\ell^\mathrm{ref})| / \max|s^2\xi_\ell^\mathrm{ref}|$ over $20 < s < 250$ Mpc.

**Accuracy.** The first call (bisection and storing the rules) takes 0.16 s on eight threads of an Apple M3 and agrees with the reference to $4\times10^{-4}$ for all three multipoles, `hankl` to $10^{-2}$ for $\xi_0$. The stored rules have $3.3\times10^5$ nodes, and $W$ ($1440\times256$) takes 0.6 s to build. We then reuse the rules of the fiducial cosmology for ten cosmologies drawn uniformly from $0.15 \le \Omega_\mathrm{c} \le 0.5$, $0.5 \le h \le 1$, $0.6 \le \sigma_8 \le 1$ and $0.8 \le n_\mathrm{s} \le 1.2$. Over all of them, `update_integrand` deviates from a new instance by at most $2.6\times10^{-3}$ (all redshifts) and from the reference by at most $2.9\times10^{-3}$ ($z = 0$), compared with $3\times10^{-3}$ for a new instance and $2.9\times10^{-2}$ for `hankl`. The matrix product reproduces `update_integrand` to $4\times10^{-15}$.

**Speed.** \autoref{tab:repeat} lists the time per cosmology. A repeated call is about a hundred times faster than a new instance and five times faster than `hankl`; on the CPU, however, the cost is then dominated by the power spectra from `CCL`. We therefore also implement the full model in `jax`: the @eisenstein_1998 transfer function, the $\sigma_8$ normalisation, and the growth factor and rate from the growth equation in $\ln a$, integrated with 64 fixed fourth-order Runge–Kutta steps from $a = 10^{-3}$. These agree with `CCL` to $5\times10^{-6}$ in $P_\mathrm{lin}$ and $10^{-5}$ in $f$, and the resulting $\xi_\ell$ agree with `CCL` and `update_integrand` to $2\times10^{-5}$. Power spectra and integrals together then take 0.2–0.4 ms per cosmology, a hundred times less than with `CCL` and either `pylevin` or `hankl`.

| Method (per cosmology) | Time [ms] |
|:--|--:|
| *Integrals only (1440)* | |
| new `pylevin` instance | 191 |
| `hankl` | 9.3 |
| `update_integrand` + repeated call | 1.8 |
| matrix product $W\boldsymbol{f}$ (`jax`) | 0.68 |
| *Power spectra and integrals* | |
| `CCL` alone | 33 |
| `CCL` + `hankl` | 34 |
| `CCL` + `update_integrand` + repeated call | 30 |
| `jax` model, one cosmology | 0.37 |
| `jax` model, batch of 1000 cosmologies | 0.19 |

: Time per cosmology for the 1440 integrals of $\xi_{0,2,4}$ at six redshifts, on an Apple M3 (eight threads for `pylevin`, `jax` on the CPU). \label{tab:repeat}

**Inference.** As a mock measurement, we take the noiseless model at the fiducial parameters for $30 < s < 160$ Mpc (630 data points) with uncorrelated errors on $s^2\xi_\ell$ of 2% of the peak of $s^2\xi_0$ at each redshift, and sample $\Omega_\mathrm{c}$, $h$, $\sigma_8$, $n_\mathrm{s}$ and $b$ (flat priors on the box above, and $1 \le b \le 3$) with `emcee` [@foreman-mackey_2013]: 128 walkers, 5000 steps, the first 1000 discarded. With `vectorize=True`, each stretch move passes half of the walkers to a single batched evaluation of the `jax` model. The $6.4\times10^5$ likelihood evaluations take 184 s (0.29 ms each; autocorrelation times $\approx 50$ steps, acceptance fraction 0.55), where `CCL` with `update_integrand` would take 5.3 h and `CCL` with `hankl` 6.1 h. Since the model is differentiable, `jax.jacfwd` also gives the Fisher matrix, whose marginal errors agree with those of the chain to within 4%. Recomputing $\chi^2$ for 20 points of the chain with `CCL` and `update_integrand` changes it by at most 0.01, whereas with `hankl` it changes by up to 14, for $\chi^2$ between 0.2 and 13.6: at this precision, the accuracy of the FFTLog transform is not sufficient, whereas the stored rules of `pylevin` are.

# Acknowledgements

I would like to thank Andrina Nicola and Paul Rogozenski for their help fixing issues with the CCL non-Limber comparison.

# References
