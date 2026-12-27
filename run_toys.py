"""Train toy proposals and save unweighting-efficiency-versus-step data."""
import argparse

from flow_cert.experiment import add_arguments, run_experiment
from flow_cert.targets import TOY_NAMES, toy_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*TOY_NAMES, "all"), default="ring")
    add_arguments(parser, default_path="both")
    args = parser.parse_args()
    for name in TOY_NAMES if args.target == "all" else (args.target,):
        stem = args.name or f"toy_{name}_seed{args.seed}"
        if args.target == "all" and args.name:
            stem = f"{stem}_{name}"
        run_experiment(toy_target(name), args, args.out_dir/f"{stem}.json", f"Toy target: {name}")


if __name__ == "__main__":
    main()
