# Flow-matched event proposals

Two JAX/Flax entry scripts train importance-weighted proposals and save the
data for **unweighting efficiency versus inference steps**, including the
invertibility breakpoint. Both use fixed Fourier time features, tanh networks and
either linear or sine/cosine interpolation.
The Euler sampler evaluates the MLP's analytic spatial Jacobian alongside
the velocity, reusing hidden activations, and computes each step's log-determinant.

`VelocityMLP(act="tanh")` owns the activation and its Lipschitz bounds.
Only `tanh` is implemented; other names raise `NotImplementedError` during
evaluation or bound computation. To add an activation, extend `_activation`
with its function, analytic derivative and global derivative interval.
`model.lipschitz_bounds(params)` returns both bounds, while
`model.lipschitz_bound(params)` returns the default LipLT bound.

```bash
python -m pip install -e .
python run_toys.py --target ring
python run_jets.py --n_jets 1
```

For an NVIDIA GPU on Linux, install the matching CUDA 12 stack in one step:

```bash
python -m pip install -e ".[gpu]"
```

This installs CUDA runtime libraries through pip; a compatible NVIDIA driver
must already be installed. The explicit CUDA plugin extra handles the
JAX 0.5.3 dependency-metadata issue. Check GPU availability with
`JAX_PLATFORMS=cuda python -c "import jax; print(jax.devices())"`.
The scripts use the GPU automatically. Flow parameters, training, Jacobians,
spatial bounds and physics calculations use float32 (complex64 for amplitudes).
Matrix products request full float32 precision. Apple's Metal backend is not
part of this installation.

The toy script compares both paths by default. Available targets are `ring`,
`gaussian`, `imbalanced`, `moons`, `wavy`, and `all`. The physics script defaults
to linear interpolation; `--path sincos` selects sine/cosine and `--path both`
compares them.

```bash
python run_toys.py --target all --path both
python run_jets.py --n_jets 2 --path both --name z_2j
```

## Training

Every update draws a fresh batch from a frozen proposal, evaluates the target,
uses the importance-weighted FM loss once, and discards the points. The first
proposal is Gaussian; the current network becomes a frozen proposal every
100 updates. Proposal densities always come from the executed residual maps.
Only density evaluations are used, including for toys with known samplers.

A discarded Gaussian pilot fixes the weight normalization scale. Training
does not normalize each minibatch independently or clip importance weights.
AdamW has fixed weight decay 1e-4. The loss is averaged over 100-update windows;
five checks without a 0.1% relative improvement stop training. The best
window's end parameters are retained. This is a noisy stopping heuristic,
bounded by `--max_updates`, rather than a guarantee of convergence.

Shared settings (`--help` lists defaults):

Integer arguments accept scientific notation: for example, `--n_samples 1e6`,
`--batch_size 1e3` and `--max_updates 1e4`. Values must represent finite whole
numbers; fractional counts are rejected.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `--path` | toys: `both`; jets: `linear` | `linear`, `sincos`, or `both` |
| `--seed` | 0 | Training and survey randomness |
| `--hidden_size` | 64 | Hidden-layer width |
| `--num_hidden_layers` | 2 | Hidden-layer count |
| `--batch_size` | 512 | Training batch size and inference chunk size |
| `--learning_rate` | 0.001 | AdamW learning rate |
| `--max_updates` | 10000 | Maximum training updates |
| `--n_samples` | 4096 | Points per inference count and survey; three surveys |
| `--step_increment` | automatic | Fixed increment in inference step count |
| `--max_inference_steps` | 5 × rounded bound | Safety cap; round B up to the step increment first |
| `--name` | target and seed | Output filename without `.json` |
| `--out_dir` | `results` | Directory containing the named JSON files |

## Jet process

The physics target is **u ubar → Z + n gluons**, for `--n_jets 0` through `5`,
including both beam assignments. It is a fixed partonic channel, rather than
an inclusive sum over all Z+jets subprocesses. The retained code includes
the generated matrix elements, phase-space Jacobian, central NNPDF4.0 LO PDFs,
running coupling, flux and conversion to pb.

Physics options are `--sqrt_s 13000`, `--pt_cut 20`, `--y_cut 5` and
`--deltar_cut 0.4`. Energies and transverse momenta are in GeV. The scale for
PDFs and alpha_s is `(sqrt(m_Z**2 + pT_Z**2) + sum(pT_gluons))/2`.
The on-shell Z mass is 91.1876 GeV. No PDF downloads or external generator are
needed. Required bundled-source notices are in
[THIRD_PARTY_LICENSES.md](flow_cert/cross_section/THIRD_PARTY_LICENSES.md).

Physics evaluations use chunks of up to 2048 events; smaller batches are
evaluated directly without padding to that size. The matrix element is only
evaluated, with no differentiation through it.

Flow coordinates z map to phase-space random numbers r=Phi(z), using the
Gaussian CDF. The complete CDF Jacobian is included in the target and proposal
density conversions. Trials failing cuts retain zero weight. Cube boundaries
caused by CDF rounding are assigned zero target density without clipping.

## Inference scan

The global spatial bound B uses LipLT: split tanh into a linear term and a
1/2-Lipschitz remainder, then combine spectral norms of consecutive matrix
products through the multilayer recurrence. This retains interactions between
layers that the product of individual spectral norms discards. See
[Fazlyab et al., Theorem 3](https://arxiv.org/abs/2310.00116).
The command output prints both `B(LipLT)` and the old `B(product)` at
initialization, each training check, and the final scan. Only LipLT controls
proposal steps, scan settings, certification flags and the plotted breakpoint.
Bounds are computed once for each frozen training proposal and once for the
final scan, then reused across sample batches.
For uniform Euler steps, **N > B** is the sufficient invertibility condition;
the actual float32 step size is checked as well. No `rho` parameter is needed.
The network and time-conditioning weights are frozen during each scan.

The anchor A rounds the smallest admissible integer M up to a multiple of 5
when M<50, otherwise 10. The default increment is A/4 rounded up to a simple
1/2/5 × power-of-ten value. The scan starts at N=1 and then uses fixed increments
in **step count**, with the first certified count and the final cap also included.
The default cap is five times B rounded up to the increment, with at least one
increment used when B=0. For example, B=17.03 gives A=20 and increment 5:
round B up to 20, then cap at 100. Counts are 1, 5, 10, 15, 18, 20, 25, ...,
100, unless the plateau test stops earlier. Override the increment with
`--step_increment 5` or the cap with `--max_inference_steps 100`.

After reaching 4A, the scan tests whether all three certified efficiency curves
have flattened over a full doubling in N. Changes must be within both 1%
relative and 0.5 percentage points, including a two-standard-error allowance
on paired survey differences. Three consecutive successful checks stop the
scan. Large uncertainty and all-zero weights prevent this stopping test from
passing. Otherwise the scan reaches its cap. The summary records
which condition stopped it. This is a practical plateau heuristic, not a
guarantee of asymptotic convergence.

The optional plotting helper uses a linear step-count axis fixed to 5–100.
Probes outside this plotting window remain in the summary. A dashed segment connects the last uncertified
estimate to the first certified point.
Plots shade the uncertified region and mark N=B with dashed lines. Below-cutoff
points have hollow markers and dashed connecting lines: their single-branch
Jacobian expressions give **heuristic efficiency estimates**, since multiple
preimages could contribute to the true density. Positive sampled determinants
alone do not establish global invertibility. A failed determinant/finiteness
check marks the entire count with a cross; no efficiency is assigned and no
subset of passing samples is reported. Training proposals and the plateau
test use certified counts only. Each
efficiency is averaged over three independent surveys; error bars are their
standard errors for the fixed model. Latent draws are shared across paths and
counts within a survey. Full spatial Jacobian determinants describe the
discrete map actually sampled; no reverse solve is required.

Three panels use integral-tail allowances 0, 0.001 and 0.01. The reported ratio
is mean(w)/threshold, with at most the indicated fraction of the observed
integral strictly above the threshold. It can differ from clipped acceptance
when overweights occur. Finite surveys do not prove a rejection envelope.

## Outputs and validation

Each experiment writes only one consolidated JSON file. Use `--name` to set
its filename without the suffix, for example:

```bash
python run_jets.py --n_jets 1 --hidden_size 128 --name wide
```

This writes **`results/wide.json`**. The directory defaults to `results` and
can be changed with `--out_dir`. Without `--name`, jet runs use
`z_<n_jets>j_seed<seed>.json` and toy runs use `toy_<target>_seed<seed>.json`.
For `run_toys.py --target all --name study`, the target names are appended,
giving `results/study_ring.json`, `results/study_gaussian.json`, and so on.
Both paths, when requested, are included in the same file for each target.
Format 2 contains:

- `config`: output name, network width/depth, seed, selected paths, batch size, learning
  rate, training budget and requested scan settings;
- `target`, `n_samples`, `repeats`, `tails`, and arithmetic/JAX metadata;
- `results`: per-path training history, Lipschitz bounds, invertibility
  breakpoint, actual scan settings, stop reason, and per-step efficiencies,
  standard errors, individual survey statistics and certification/failure flags.

For new runs, `bound` is the LipLT value and `bound_method` is `liplt`;
`spectral_product_bound` retains the old bound for comparison. Training history
also records both bounds, and `initial_bounds` records their initialized values.
Existing summaries keep their original bounds; they cannot be recomputed without
the trained parameters, which are not saved.

This file is sufficient to recreate the efficiency plots later. No model
checkpoints, raw weights, samples, momenta, per-path summaries or plots are
saved automatically. The named summary is updated after each completed path.
The optional `plot_efficiency` helper can render figures from its `title`
and `results` fields when explicitly called during later analysis.

Each invocation trains and evaluates afresh, overwriting only its named JSON
file. Other result files, legacy output directories and notes are preserved.
Use a different `--name` to retain another run in the same directory.

Short end-to-end checks (small budgets, not performance benchmarks):

```bash
python run_toys.py --target ring --max_updates 100 --batch_size 64 \
  --n_samples 512 --name toys_validation
python run_jets.py --n_jets 1 --path both --max_updates 200 --batch_size 64 \
  --n_samples 512 --name jets_validation
python -m unittest discover -s tests -v
```

Tests cover streaming data/refresh/stopping, path derivatives, importance
weights including zero-weight trials, strict step admission, affine-map
densities and analytic inversion, and physics parity/conservation checks.
Output tests check filename selection and that overwriting a named summary
retains the plotting data and network configuration while preserving other
runs and notes. Scan tests cover plateau detection, uncertainty, failed probes, and a folding
counterexample to interpreting positive sampled Jacobians as a density proof.
Physics parity is checked against the retained float64 references with a 0.1%
relative tolerance and identical cut decisions on those reference points.
Bounds and determinants use ordinary float32 arithmetic without verified
rounding guarantees. Both bounds are sufficient upper bounds in exact
arithmetic; failure of their tests does not establish that a step is noninvertible.

The paper draft is [paper/main.tex](paper/main.tex). Build it with
`make -C paper`; its source describes only the retained implementation.
