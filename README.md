# Flow-matched event proposals

Two JAX/Flax entry scripts train importance-weighted proposals and produce
**unweighting efficiency versus inference steps**, with the invertibility
breakpoint shown. Both use fixed Fourier time features, tanh networks and
either linear or sine/cosine interpolation.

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
The scripts use the GPU automatically. Apple's Metal backend does not support
the float64/complex128 arithmetic required by this code.

The toy script compares both paths by default. Available targets are `ring`,
`gaussian`, `imbalanced`, `moons`, `wavy`, and `all`. The physics script defaults
to linear interpolation; `--path sincos` selects sine/cosine and `--path both`
compares them.

```bash
python run_toys.py --target all --path both
python run_jets.py --n_jets 2 --path both --out_dir results/z_2j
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
| `--out_dir` | automatic | Output directory |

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

Flow coordinates z map to phase-space random numbers r=Phi(z), using the
Gaussian CDF. The complete CDF Jacobian is included in the target and proposal
density conversions. Trials failing cuts retain zero weight. Cube boundaries
caused by CDF rounding are assigned zero target density without clipping.

## Inference scan

The global spatial bound is the product B of spatial matrix spectral norms.
For uniform Euler steps, **N > B** is the sufficient invertibility condition;
actual float64 spacings are checked as well. No `rho` parameter is needed.
The network and time-conditioning weights are frozen during each scan.

The scan starts at the smallest admissible integer M. Its anchor rounds M up
to a multiple of 5 when M<50, otherwise 10. Counts then probe the first valid
N and rounded factors `1, 1.25, 1.5, 2, 3, 4, 6, 8` of that anchor. For example,
B=53.2 gives M=54, anchor=60 and counts 54, 60, 80, 90, 120, 180, 240, 360, 480.
Different trained jet multiplicities therefore use different ranges naturally.

Plots shade the uncertified region and mark N=B with dashed lines. Each
efficiency is averaged over three independent surveys; error bars are their
standard errors for the fixed model. Latent draws are shared across paths and
counts within a survey. Full spatial Jacobian determinants describe the
discrete map actually sampled; no reverse solve is required.

Three panels use integral-tail allowances 0, 0.001 and 0.01. The reported ratio
is mean(w)/threshold, with at most the indicated fraction of the observed
integral strictly above the threshold. It can differ from clipped acceptance
when overweights occur. Finite surveys do not prove a rejection envelope.
The exported samples are **weighted proposals**.

## Outputs and validation

Each experiment writes `efficiency_vs_steps.png`, the corresponding PDF, and
`summary.json`. Each path directory contains:

- `model.pkl`: fitted parameters, configuration and training history;
- `summary.json`: bound, breakpoint, anchor and all survey statistics;
- `weights_N.npz`: log weights and cache metadata for each count;
- `samples.npz`: the first survey at the largest inference count. Physics
  samples additionally include random numbers, cube log densities and
  four-momenta ordered as incoming partons, Z, then gluons, each (E,px,py,pz).

Matching completed models and surveys are reused on reruns. Use a new output
directory when changing training settings. Pickle checkpoints are intended
for trusted local files.

Short end-to-end checks (small budgets, not performance benchmarks):

```bash
python run_toys.py --target ring --max_updates 100 --batch_size 64 \
  --n_samples 512 --out_dir results/toys_validation
python run_jets.py --n_jets 1 --path both --max_updates 200 --batch_size 64 \
  --n_samples 512 --out_dir results/jets_validation
python -m unittest discover -s tests -v
```

Tests cover streaming data/refresh/stopping, path derivatives, importance
weights including zero-weight trials, strict step admission, affine-map
densities and analytic inversion, and physics parity/conservation checks.
Bounds and determinants use ordinary float64 arithmetic without verified
rounding guarantees. The spectral product is a sufficient upper bound;
failure of its test does not establish that a step is noninvertible.

The paper draft is [paper/main.tex](paper/main.tex). Build it with
`make -C paper`; its source describes only the retained implementation.
