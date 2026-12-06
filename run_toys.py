"""Train toy proposals and plot unweighting efficiency versus inference steps."""
import argparse
from pathlib import Path

from flow_cert.experiment import add_arguments, run_experiment
from flow_cert.targets import TOY_NAMES, toy_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=(*TOY_NAMES, "all"), default="ring")
    add_arguments(parser, default_path="both")
    args = parser.parse_args()
    root = args.out_dir or Path("results")/f"toys_seed{args.seed}"
    for name in TOY_NAMES if args.target == "all" else (args.target,):
        run_experiment(toy_target(name), args, root/name, f"Toy target: {name}")


if __name__ == "__main__":
    main()
