"""Train a Z+gluons proposal and plot efficiency versus inference steps."""
import argparse
from pathlib import Path

from flow_cert.cross_section.target import ZJets
from flow_cert.experiment import add_arguments, integer, run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n_jets", type=integer, choices=range(6), default=1)
    parser.add_argument("--sqrt_s", type=float, default=13000., help="Hadronic collision energy in GeV.")
    parser.add_argument("--pt_cut", type=float, default=20., help="Minimum gluon transverse momentum in GeV.")
    parser.add_argument("--y_cut", type=float, default=5., help="Maximum absolute rapidity.")
    parser.add_argument("--deltar_cut", type=float, default=.4, help="Minimum pairwise gluon separation.")
    add_arguments(parser, default_path="linear")
    args = parser.parse_args()
    target = ZJets(n_jets=args.n_jets, sqrt_s=args.sqrt_s, pt_cut=args.pt_cut,
                   y_cut=args.y_cut, deltar_cut=args.deltar_cut)
    out_dir = args.out_dir or Path("results")/f"z_{args.n_jets}j_seed{args.seed}"
    run_experiment(target, args, out_dir, f"u ubar → Z + {args.n_jets} gluons")


if __name__ == "__main__":
    main()
