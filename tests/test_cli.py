import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

from flow_cert.experiment import add_arguments, integer, run_experiment
from flow_cert.flow import minimum_steps, step_counts
from flow_cert.targets import Gaussian
import run_jets


class CliTests(unittest.TestCase):
    def test_scientific_notation_counts_are_exact(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser, default_path="linear")
        args = parser.parse_args(["--n_samples", "1e6", "--batch_size", "2.5e3",
                                  "--max_updates", "3E2", "--hidden_size", "6.4e1",
                                  "--num_hidden_layers", "2e0", "--seed", "1e1",
                                  "--step_increment", "5e0", "--max_inference_steps", "1e3"])
        self.assertEqual((args.n_samples, args.batch_size, args.max_updates,
                          args.hidden_size, args.num_hidden_layers, args.seed),
                         (1000000, 2500, 300, 64, 2, 10))
        self.assertEqual((args.step_increment, args.max_inference_steps), (5, 1000))
        self.assertEqual(integer("9007199254740993"), 9007199254740993)
        for value in ("1.5", "1e-1", "nan", "inf", "-inf", "invalid"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                integer(value)

    def test_jet_entry_point_accepts_scientific_counts(self):
        with patch("sys.argv", ["run_jets.py", "--n_jets", "1e0", "--n_samples", "1e6",
                                "--batch_size", "1e3"]), \
                patch("run_jets.ZJets") as target, patch("run_jets.run_experiment") as run:
            run_jets.main()
        self.assertEqual(target.call_args.kwargs["n_jets"], 1)
        args = run.call_args.args[1]
        self.assertEqual(args.n_samples, 1000000)
        self.assertEqual(args.batch_size, 1000)

    def test_changed_settings_overwrite_all_old_results_and_preserve_notes(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser, default_path="both")
        args = parser.parse_args(["--hidden_size", "4", "--num_hidden_layers", "1",
                                  "--max_updates", "1", "--batch_size", "4", "--n_samples", "4"])

        def short_scan(bound, increment, max_steps):
            anchor, counts = step_counts(bound)
            return anchor, sorted({1, minimum_steps(bound)})

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"linear").mkdir()
            (folder/"linear/model.pkl").write_bytes(b"not a valid old checkpoint")
            (folder/"notes.txt").write_text("keep this")
            with patch("flow_cert.experiment.step_counts", side_effect=short_scan), \
                    patch("flow_cert.experiment.plot_efficiency") as plot, redirect_stdout(StringIO()):
                run_experiment(Gaussian(), args, folder, "test")
                self.assertTrue((folder/"sincos/model.pkl").exists())
                (folder/"linear/weights_999999.npz").write_bytes(b"stale")
                (folder/"sincos/notes.txt").write_text("also keep this")
                (folder/"efficiency_vs_steps.png").write_bytes(b"old plot")
                args.path, args.batch_size, args.max_updates, args.n_samples = "linear", 3, 2, 6
                run_experiment(Gaussian(), args, folder, "test")
                self.assertEqual(plot.call_count, 2)
            with (folder/"linear/model.pkl").open("rb") as stream:
                model = pickle.load(stream)
            self.assertEqual(model["config"]["batch_size"], 3)
            self.assertEqual(model["training"]["updates"], 2)
            self.assertEqual(json.loads((folder/"summary.json").read_text())["n_samples"], 6)
            self.assertFalse((folder/"linear/weights_999999.npz").exists())
            self.assertFalse((folder/"sincos/model.pkl").exists())
            self.assertEqual(list((folder/"sincos").glob("weights_*.npz")), [])
            self.assertFalse((folder/"efficiency_vs_steps.png").exists())
            self.assertEqual((folder/"notes.txt").read_text(), "keep this")
            self.assertEqual((folder/"sincos/notes.txt").read_text(), "also keep this")

    def test_invalid_settings_preserve_previous_results(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser, default_path="linear")
        args = parser.parse_args(["--max_updates", "0"])
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp)/"summary.json"
            summary.write_text("previous results")
            with self.assertRaises(ValueError):
                run_experiment(Gaussian(), args, tmp, "test")
            self.assertEqual(summary.read_text(), "previous results")
