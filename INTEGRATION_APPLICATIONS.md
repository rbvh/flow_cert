# Integration applications beyond particle physics

Literature notes, 8 December 2026. These are candidate applications, not
evidence that our particular implementation outperforms existing methods.

## General setting

The strongest fit is a nonnegative integrand in roughly ten dimensions, with
correlations, narrow peaks or multiple modes, and enough evaluations to
justify learning a proposal. Given a frozen proposal with known density,

\[
I=\int f(x)\,dx,\qquad
\widehat I=\frac1M\sum_{i=1}^{M}\frac{f(X_i)}{q_\theta(X_i)},
\quad X_i\overset{\mathrm{iid}}\sim q_\theta.
\]

With adequate support and fresh evaluation samples, this estimator is
unbiased in exact arithmetic. Proposal quality controls variance; finite
variance additionally requires \(\int f(x)^2/q_\theta(x)\,dx<\infty\).
For integration we retain weighted samples; unweighting is unnecessary.

## Concrete literature examples

| Application | Integral / size | Paper |
| --- | --- | --- |
| Structural reliability | Failure probability, \(\int \mathbf1_{\rm fail}(x)p_{\rm input}(x)\,dx\). Includes a **9-variable cantilever tube**. | Dasgupta & Johnson, [REIN: Reliability Estimation via Importance sampling with Normalizing flows](https://doi.org/10.1016/j.ress.2023.109729), 2024. |
| Exoplanet atmospheres | Bayesian evidence, \(\int p(d\mid\theta)p(\theta)\,d\theta\), for **16 atmospheric parameters**. Combines flow matching with importance sampling. | Gebhard et al., [Flow Matching for Atmospheric Retrieval of Exoplanets](https://arxiv.org/abs/2410.21477), 2024. |
| Gravitational-wave astronomy | Evidence and posterior integrals in **15 dimensions**, using learned proposals and likelihood-based importance weights. | Dax et al., [Neural Importance Sampling for Rapid and Reliable Gravitational-Wave Inference](https://arxiv.org/abs/2210.05686), 2023. |
| Statistical mechanics | Boltzmann distributions and potential partition-function applications. Includes the **8D DW-4** four-particle double-well benchmark. | Dern et al., [Energy-Weighted Flow Matching](https://arxiv.org/abs/2509.03726), 2025, revised 2026. The published experiments focus on sampling; partition-function estimation would be an additional test. |
| Computational optics / rendering | Light-transport integrals: 2D angular integrals and higher-dimensional light-path prefixes. | Müller et al., [Neural Importance Sampling](https://arxiv.org/abs/1808.03856), 2019. Better samples did not always compensate for neural-network overhead. |

The exoplanet paper is a particularly close application: its continuous flow
uses ODE-based density evaluation. EWFM is close to our density-only training
setup and explicitly reports imperfect CNF densities and unstable ESS
measurements; see [Appendix D.2–D.3](https://arxiv.org/html/2509.03726v2).
This motivates testing our discrete-map densities, but does not establish
that density inconsistencies explain all of their difficulties.

## Comparison with MCMC

- **Absolute integrals:** a normalized importance proposal gives the integral
  directly. Ordinary MCMC targeting \(f/I\) does not directly give \(I\);
  evidence estimation needs additional machinery such as bridge sampling,
  thermodynamic integration or annealed importance sampling.
- **Normalized expectations:** well-mixing MCMC can be simpler and cheaper,
  without learning a global proposal or suffering importance-weight variance.
- **Parallel sampling:** our final proposal generates independent samples in
  batches. However, missed modes or light proposal tails can produce enormous
  weights. Invertibility alone does not ensure good overlap.
- **Total cost matters:** include training and Jacobian evaluation. Some
  astronomy methods amortize training over many observations; our current
  implementation trains separately for each target.

Conventional coupling/spline flows already have densities consistent with
their sampling maps. Our construction needs to demonstrate that the benefits
of flow matching justify its repeated Jacobian calculations.

## Suggested next tests

Start with the **9-variable cantilever tube** as a concrete applied integration
problem. Exoplanet retrieval is the closest flow-matching application, but
requires a larger scientific software setup. DW-4 is a useful controlled
statistical-mechanics benchmark.

Compare integral error against **total wall time**, including training, and
target-evaluation count. Report weight variance/ESS rather than relying on
unweighting efficiency alone. Baselines should include a conventional
normalizing flow, VEGAS+, randomized quasi-Monte Carlo, and an appropriate
MCMC-based integration method. For evidence, consider AIS/SMC or nested
sampling rather than a plain posterior sampler.

Lepage's [Adaptive Multidimensional Integration: VEGAS Enhanced](https://arxiv.org/abs/2009.05112)
includes Bayesian examples at 3 and 21 dimensions and is a useful reminder
that moderate dimensionality alone does not justify a neural proposal.
