"""Shared training, adaptive step scans and efficiency plots for both scripts."""
import argparse
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import pickle

import jax
import jax.numpy as jnp
import numpy as np

from flow_cert.flow import (
    InvalidResidualMap, admissible, lipschitz_bound, minimum_steps, normal_log_prob,
    sample, scan_increment, step_counts,
)
from flow_cert.model import VelocityMLP
from flow_cert.train import train


TAILS = (0., .001, .01)
REPEATS = 3


def integer(value):
    """Accept exact whole numbers, including scientific notation, for CLI counts."""
    try:
        number = Decimal(value)
    except InvalidOperation as error:
        raise argparse.ArgumentTypeError(f"Expected a whole number, got {value!r}.") from error
    if not number.is_finite() or number != number.to_integral_value():
        raise argparse.ArgumentTypeError(f"Expected a finite whole number, got {value!r}.")
    return int(number)


def add_arguments(parser, default_path):
    parser.add_argument("--path", choices=("linear", "sincos", "both"), default=default_path)
    parser.add_argument("--seed", type=integer, default=0)
    parser.add_argument("--hidden_size", type=integer, default=64)
    parser.add_argument("--num_hidden_layers", type=integer, default=2)
    parser.add_argument("--batch_size", type=integer, default=512)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--max_updates", type=integer, default=10000)
    parser.add_argument("--n_samples", type=integer, default=4096, help="Samples per inference count and independent survey (three surveys); e.g. 1e6.")
    parser.add_argument("--step_increment", type=integer, help="Fixed increment in inference counts; default scales with the bound.")
    parser.add_argument("--max_inference_steps", type=integer, help="Scan safety cap; default is 5 times the bound rounded up to the step increment.")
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


def survey(model, params, density, n_steps, n_samples, batch_size, seed, *, allow_uncertified=False):
    points, densities, weights = [], [], []
    for start in range(0, n_samples, batch_size):
        key = jax.random.fold_in(jax.random.PRNGKey(seed), start//batch_size)
        x, log_q = sample(model, params, key, min(batch_size, n_samples-start), n_steps,
                          allow_uncertified=allow_uncertified)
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


def clear_results(out_dir):
    """Remove generated artifacts from prior runs, preserving unrelated files."""
    for name in ("summary.json", "efficiency_vs_steps.png", "efficiency_vs_steps.pdf"):
        (out_dir/name).unlink(missing_ok=True)
    for path in ("linear", "sincos"):
        folder = out_dir/path
        for pattern in ("model.pkl", "summary.json", "samples.npz", "weights_*.npz"):
            for file in folder.glob(pattern):
                file.unlink()


def plateau_reached(points, anchor):
    """Finite-survey plateau heuristic, using certified points only.

    Inspect a full doubling in N after reaching 4*anchor. Require all three
    tail curves to vary by <= min(0.005 absolute, 1% relative), including a
    two-SE allowance on paired survey differences. Large uncertainty prevents
    stopping rather than being interpreted as evidence for a plateau.
    """
    valid = [p for p in points if p["certified"] and p["status"] == "ok"]
    if len(valid) < 4 or valid[-1]["n_steps"] < 4*anchor:
        return False
    earlier = [i for i, p in enumerate(valid) if p["n_steps"] <= valid[-1]["n_steps"]/2]
    if not earlier:
        return False
    window = valid[earlier[-1]:]
    if len(window) < 4:
        return False
    for tail in TAILS:
        values = np.array([[s["epsilon"][str(tail)] for s in p["surveys"]] for p in window])
        means = values.mean(axis=1)
        if np.any(means <= 0):
            return False
        tolerance = min(.005, .01*means[-1])
        paired = values-values[-1]
        upper = np.abs(paired.mean(axis=1))+2*paired.std(axis=1, ddof=1)/np.sqrt(REPEATS)
        if np.ptp(means) > tolerance or np.max(upper) > tolerance:
            return False
    return True


def scan_model(model, params, target, density, args, folder, path):
    bound = lipschitz_bound(params)
    anchor, counts = step_counts(bound, args.step_increment, args.max_inference_steps)
    increment = args.step_increment or scan_increment(anchor)
    result = {"path": path, "bound": bound, "minimum_steps": minimum_steps(bound),
              "anchor": anchor, "step_increment": increment, "max_inference_steps": counts[-1],
              "scan_stop_reason": "max_inference_steps", "points": [], "sample_steps": None,
              "plateau_rule": {"relative": .01, "absolute": .005, "paired_se_multiplier": 2,
                               "consecutive_checks": 3, "minimum_anchor_multiple": 4}}
    print(f"{path}: B={bound:.5f}, first certified N={result['minimum_steps']}, increment={increment}", flush=True)
    flat_checks, last_samples = 0, None
    for n_steps in counts:
        certified = admissible(bound, n_steps)
        point = {"n_steps": n_steps, "certified": certified, "status": "ok",
                 "density_status": "discrete_map" if certified else "uncertified_single_branch_estimate"}
        surveys, first_samples = [], None
        try:
            for repeat in range(REPEATS):
                x, log_q, log_w = survey(model, params, density, n_steps, args.n_samples,
                                         args.batch_size, args.seed+100000+repeat,
                                         allow_uncertified=not certified)
                surveys.append(log_w)
                if repeat == 0:
                    first_samples = (x, log_q, log_w)
        except InvalidResidualMap as error:
            if certified:
                raise
            point.update(status="invalid_sampled_map", error=str(error), efficiency=None, surveys=[])
            result["points"].append(point)
            print(f"{path}: N={n_steps:5d}, exploratory map failed a sampled Jacobian/finiteness check", flush=True)
            continue
        log_weights = np.stack(surveys)
        signature = {"n_samples": args.n_samples, "seed": args.seed, "repeats": REPEATS,
                     "batch_size": args.batch_size, "n_steps": n_steps,
                     "certified": certified, "density_status": point["density_status"]}
        np.savez_compressed(folder/f"weights_{n_steps}.npz", signature=json.dumps(signature), log_weights=log_weights)
        stats = [importance_statistics(w) for w in log_weights]
        aggregate = {}
        for tail in TAILS:
            values = np.array([s["epsilon"][str(tail)] for s in stats])
            aggregate[str(tail)] = {"mean": float(values.mean()), "standard_error": float(values.std(ddof=1)/np.sqrt(REPEATS))}
        point.update(efficiency=aggregate, surveys=stats)
        result["points"].append(point)
        kind = "certified" if certified else "UNCERTIFIED single-branch estimate"
        print(f"{path}: N={n_steps:5d}, UE(0.001)={100*aggregate['0.001']['mean']:.2f}% [{kind}]", flush=True)
        if certified:
            last_samples = first_samples
            result["sample_steps"] = n_steps
            flat_checks = flat_checks+1 if plateau_reached(result["points"], anchor) else 0
            if flat_checks >= 3:
                result["scan_stop_reason"] = "efficiency_plateau"
                break
    if last_samples is not None:
        save_events(folder/"samples.npz", target, *last_samples)
    print(f"{path}: scan stopped at N={result['points'][-1]['n_steps']} ({result['scan_stop_reason']})", flush=True)
    return result


def run_experiment(target, args, out_dir, title):
    if args.n_samples < 2 or args.batch_size < 1:
        raise ValueError("Need at least two survey samples and a positive batch size.")
    if (args.hidden_size < 1 or args.num_hidden_layers < 1 or args.max_updates < 1
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
            or args.path not in ("linear", "sincos", "both")):
        raise ValueError("Invalid network, training or interpolation settings.")
    if ((args.step_increment is not None and args.step_increment < 1)
            or (args.max_inference_steps is not None and args.max_inference_steps < 1)):
        raise ValueError("Scan increment and maximum step count must be positive.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_results(out_dir)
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
        init_key, train_key = jax.random.split(jax.random.PRNGKey(args.seed))
        params = model.init(init_key, jnp.zeros(target.dim), 0.)
        params, training = train(model, params, target, train_key, path, args.batch_size,
                                 args.learning_rate, args.max_updates,
                                 status_fn=lambda message: print(f"{path}: {message}", flush=True))
        with (folder/"model.pkl").open("wb") as stream:
            pickle.dump({"params": jax.device_get(params), "config": config, "training": training}, stream)
        result = {"training": training, **scan_model(model, params, target, density, args, folder, path)}
        write_json(folder/"summary.json", {"config": config, **result})
        results.append(result)
    write_json(out_dir/"summary.json", {"title": title, "target": target.to_dict(), "n_samples": args.n_samples,
                                        "repeats": REPEATS, "results": results, "jax_version": jax.__version__,
                                        "arithmetic": "float32 bounds and determinants without verified rounding"})
    plot_efficiency(out_dir, title, results)
    print(f"Plot: {(out_dir/'efficiency_vs_steps.png').resolve()}", flush=True)


def plot_efficiency(out_dir, title, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator, PercentFormatter, StrMethodFormatter

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    left = max(.5, .8*min(r["points"][0]["n_steps"] for r in results))
    right = 1.1*max(r["points"][-1]["n_steps"] for r in results)
    anchor = min(r["anchor"] for r in results)
    powers = range(math.floor(math.log10(left)), math.ceil(math.log10(right))+1)
    ticks = [factor*10**power for power in powers for factor in (1, 2, 5)
             if left <= factor*10**power <= right]
    if len(ticks) > 8:
        ticks = [10**power for power in powers if left <= 10**power <= right]
        ticks = ticks[::max(1, math.ceil(len(ticks)/6))]
    if all(abs(math.log(anchor/t)) > math.log(1.6) for t in ticks):
        ticks = sorted([*ticks, anchor]) if left <= anchor <= right else ticks
    last_count = max(r["points"][-1]["n_steps"] for r in results)
    if all(abs(math.log(last_count/t)) > math.log(1.6) for t in ticks):
        ticks = sorted([*ticks, last_count])
    for ax, tail in zip(axes, TAILS):
        for i, result in enumerate(results):
            color = f"C{i}"
            for certified in (False, True):
                points = [p for p in result["points"] if p.get("status", "ok") == "ok"
                          and p.get("certified", admissible(result["bound"], p["n_steps"])) == certified]
                if points:
                    x = [p["n_steps"] for p in points]
                    y = [p["efficiency"][str(tail)]["mean"] for p in points]
                    error = [p["efficiency"][str(tail)]["standard_error"] for p in points]
                    label = f"{result['path']}, B={result['bound']:.1f}" if certified else f"{result['path']}: uncertified estimate"
                    if certified and len(points) > 20:
                        y, error = np.asarray(y), np.asarray(error)
                        ax.fill_between(x, y-error, y+error, color=color, alpha=.16)
                        ax.plot(x, y, color=color, marker="o", markersize=3, label=label)
                    else:
                        ax.errorbar(x, y, yerr=error, marker="o", capsize=3, color=color,
                                    markerfacecolor=color if certified else "white",
                                    linestyle="-" if certified else "--", label=label)
            failed = [p["n_steps"] for p in result["points"] if p.get("status", "ok") != "ok"]
            if failed:
                ax.scatter(failed, [.025]*len(failed), marker="x", color=color,
                           transform=ax.get_xaxis_transform(), label=f"{result['path']}: failed check")
            if result["bound"] > left:
                ax.axvspan(left, result["bound"], color=color, alpha=.07)
                ax.axvline(result["bound"], color=color, ls="--", lw=1)
        ax.set(xscale="log", xlim=(left, right), xlabel="Inference steps N", ylabel="Unweighting efficiency",
               title=f"Integral-tail allowance {tail:g}")
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", labelsize=11, pad=7)
        ax.set_xlabel("Inference steps N", fontsize=12, labelpad=9)
        ax.yaxis.set_major_formatter(PercentFormatter(1.))
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{title}\nDashed vertical: N=B | shaded/hollow: uncertified estimates | crosses: failed checks | errors: survey SE", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir/"efficiency_vs_steps.png", dpi=180)
    fig.savefig(out_dir/"efficiency_vs_steps.pdf")
    plt.close(fig)
