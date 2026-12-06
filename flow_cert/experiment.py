"""Shared training, adaptive step scans and efficiency plots for both scripts."""
import hashlib
import json
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np

from flow_cert.flow import lipschitz_bound, minimum_steps, normal_log_prob, sample, step_counts
from flow_cert.model import VelocityMLP
from flow_cert.train import train


TAILS = (0., .001, .01)
REPEATS = 3


def add_arguments(parser, default_path):
    parser.add_argument("--path", choices=("linear", "sincos", "both"), default=default_path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--num_hidden_layers", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--max_updates", type=int, default=10000)
    parser.add_argument("--n_samples", type=int, default=4096, help="Samples per inference count and independent survey (three surveys).")
    parser.add_argument("--out_dir", type=Path)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def importance_statistics(log_weights):
    log_weights = np.asarray(log_weights)
    if log_weights.ndim != 1 or len(log_weights) < 2 or np.isnan(log_weights).any() or np.isposinf(log_weights).any():
        raise ValueError("Need at least two finite log weights or -inf.")
    if np.isneginf(log_weights).all():
        return {"epsilon": {str(t): 0. for t in TAILS}, "ess_fraction": 0., "positive_fraction": 0.}
    weights = np.exp(log_weights-log_weights.max())
    ordered = np.sort(weights)[::-1]
    cumulative = np.cumsum(ordered)
    efficiency = {}
    for tail in TAILS:
        index = min(np.searchsorted(cumulative, tail*weights.sum(), side="right"), len(weights)-1)
        efficiency[str(tail)] = float(weights.mean()/ordered[index])
    return {"epsilon": efficiency, "ess_fraction": float(weights.sum()**2/(len(weights)*np.sum(weights**2))),
            "positive_fraction": float(np.mean(weights > 0))}


def survey(model, params, density, n_steps, n_samples, batch_size, seed):
    points, densities, weights = [], [], []
    for start in range(0, n_samples, batch_size):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), start//batch_size)
        x, log_q = sample(model, params, key, min(batch_size, n_samples-start), n_steps)
        log_w = density(x)-log_q
        points.append(np.asarray(x)); densities.append(np.asarray(log_q)); weights.append(np.asarray(log_w))
    return np.concatenate(points), np.concatenate(densities), np.concatenate(weights)


def save_events(path, target, points, log_q, log_weights):
    data = {"samples": points, "log_q": log_q, "log_weights": log_weights}
    if hasattr(target, "to_cube"):
        data.update(random_numbers=np.asarray(target.to_cube(points)),
                    log_q_cube=np.asarray(log_q-normal_log_prob(jnp.asarray(points))),
                    momenta=np.asarray(jax.jit(target.momenta)(jnp.asarray(points))))
    np.savez_compressed(path, **data)


def run_experiment(target, args, out_dir, title):
    if args.n_samples < 2 or args.batch_size < 1:
        raise ValueError("Need at least two survey samples and a positive batch size.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = VelocityMLP(dim=target.dim, hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers)
    density = jax.jit(target.log_prob)
    paths = ("linear", "sincos") if args.path == "both" else (args.path,)
    results = []
    for path in paths:
        folder = out_dir/path
        folder.mkdir(exist_ok=True)
        config = {"format": 1, "target": target.to_dict(), "path": path, "seed": args.seed,
                  "hidden_size": args.hidden_size, "num_hidden_layers": args.num_hidden_layers,
                  "batch_size": args.batch_size, "learning_rate": args.learning_rate, "max_updates": args.max_updates}
        checkpoint = folder/"model.pkl"
        if checkpoint.exists():
            with checkpoint.open("rb") as stream:
                payload = pickle.load(stream)
            if payload["config"] != config:
                raise ValueError(f"Settings differ from {checkpoint}; use a new output directory.")
            params = jax.tree.map(jnp.asarray, payload["params"])
            training = payload["training"]
            print(f"{path}: reusing {checkpoint}", flush=True)
        else:
            init_key, train_key = jax.random.split(jax.random.PRNGKey(args.seed))
            params = model.init(init_key, jnp.zeros(target.dim), 0.)
            params, training = train(model, params, target, train_key, path, args.batch_size,
                                     args.learning_rate, args.max_updates,
                                     status_fn=lambda message: print(f"{path}: {message}", flush=True))
            with checkpoint.open("wb") as stream:
                pickle.dump({"params": jax.device_get(params), "config": config, "training": training}, stream)
        bound = lipschitz_bound(params)
        anchor, counts = step_counts(bound)
        fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
        for leaf in jax.tree.leaves(params):
            fingerprint.update(np.asarray(leaf).tobytes())
        model_id = fingerprint.hexdigest()
        result = {"path": path, "bound": bound, "minimum_steps": minimum_steps(bound),
                  "anchor": anchor, "training": training, "points": []}
        print(f"{path}: B={bound:.5f}, first certified N={result['minimum_steps']}, anchor={anchor}", flush=True)
        for n_steps in counts:
            signature = {"model_id": model_id, "n_samples": args.n_samples, "seed": args.seed,
                         "repeats": REPEATS, "batch_size": args.batch_size, "n_steps": n_steps}
            cache = folder/f"weights_{n_steps}.npz"
            log_weights = None
            if cache.exists():
                with np.load(cache) as saved:
                    if json.loads(str(saved["signature"])) == signature:
                        log_weights = saved["log_weights"]
            if log_weights is None:
                surveys = []
                for repeat in range(REPEATS):
                    x, log_q, log_w = survey(model, params, density, n_steps, args.n_samples,
                                             args.batch_size, args.seed+100000+repeat)
                    surveys.append(log_w)
                    if repeat == 0 and n_steps == counts[-1]:
                        save_events(folder/"samples.npz", target, x, log_q, log_w)
                log_weights = np.stack(surveys)
                np.savez_compressed(cache, signature=json.dumps(signature), log_weights=log_weights)
            elif n_steps == counts[-1] and not (folder/"samples.npz").exists():
                x, log_q, log_w = survey(model, params, density, n_steps, args.n_samples,
                                         args.batch_size, args.seed+100000)
                save_events(folder/"samples.npz", target, x, log_q, log_w)
            stats = [importance_statistics(w) for w in log_weights]
            aggregate = {}
            for tail in TAILS:
                values = np.array([s["epsilon"][str(tail)] for s in stats])
                aggregate[str(tail)] = {"mean": float(values.mean()), "standard_error": float(values.std(ddof=1)/np.sqrt(REPEATS))}
            result["points"].append({"n_steps": n_steps, "efficiency": aggregate, "surveys": stats})
            print(f"{path}: N={n_steps:5d}, UE(0.001)={100*aggregate['0.001']['mean']:.2f}%", flush=True)
        write_json(folder/"summary.json", {"config": config, **result})
        results.append(result)
    write_json(out_dir/"summary.json", {"title": title, "target": target.to_dict(), "n_samples": args.n_samples,
                                        "repeats": REPEATS, "results": results, "jax_version": jax.__version__,
                                        "arithmetic": "float64 bounds and determinants without verified rounding"})
    plot_efficiency(out_dir, title, results)
    print(f"Plot: {(out_dir/'efficiency_vs_steps.png').resolve()}", flush=True)


def plot_efficiency(out_dir, title, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, ScalarFormatter

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    left = max(.5, .6*min(r["minimum_steps"] for r in results))
    right = 1.1*max(r["points"][-1]["n_steps"] for r in results)
    for ax, tail in zip(axes, TAILS):
        for i, result in enumerate(results):
            x = [p["n_steps"] for p in result["points"]]
            y = [p["efficiency"][str(tail)]["mean"] for p in result["points"]]
            error = [p["efficiency"][str(tail)]["standard_error"] for p in result["points"]]
            color = f"C{i}"
            ax.errorbar(x, y, yerr=error, marker="o", capsize=3, color=color,
                        label=f"{result['path']}, B={result['bound']:.1f}")
            if result["bound"] > left:
                ax.axvspan(left, result["bound"], color=color, alpha=.07)
                ax.axvline(result["bound"], color=color, ls="--", lw=1)
        ax.set(xscale="log", xlim=(left, right), xlabel="Inference steps N", ylabel="Unweighting efficiency",
               title=f"Integral-tail allowance {tail:g}")
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{title} | dashed lines: N=B; shaded: uncertified | errors: SE of three surveys", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir/"efficiency_vs_steps.png", dpi=180)
    fig.savefig(out_dir/"efficiency_vs_steps.pdf")
    plt.close(fig)
