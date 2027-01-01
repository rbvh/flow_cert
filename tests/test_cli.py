import argparse
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from flow_cert.experiment import add_arguments, integer, run_experiment
from flow_cert.flow import minimum_steps, step_counts
from flow_cert.targets import Gaussian, TOY_NAMES
import run_jets
import run_toys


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
        self.assertEqual(run.call_args.args[2], Path("results/z_1j_seed0.json"))

    def test_name_and_default_directory(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser, default_path="linear")
        args = parser.parse_args(["--name", "comparison"])
        self.assertEqual(args.name, "comparison")
        self.assertEqual(args.out_dir, Path("results"))
        for name in ("", ".", "..", "nested/run", "nested\\run", "run.json"):
            with self.subTest(name=name), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(["--name", name])

    def test_jet_named_output_and_directory_override(self):
        for options, expected in ((["--name", "wide"], Path("results/wide.json")),
                                  (["--name", "wide", "--out_dir", "custom"], Path("custom/wide.json"))):
            with patch("sys.argv", ["run_jets.py", *options]), \
                    patch("run_jets.ZJets"), patch("run_jets.run_experiment") as run:
                run_jets.main()
            self.assertEqual(run.call_args.args[2], expected)

    def test_all_toy_targets_have_distinct_filenames(self):
        for name in (None, "comparison"):
            options = [] if name is None else ["--name", name]
            with patch("sys.argv", ["run_toys.py", "--target", "all", *options]), \
                    patch("run_toys.toy_target"), patch("run_toys.run_experiment") as run:
                run_toys.main()
            expected = [Path("results")/f"{name+'_'+target if name else 'toy_'+target+'_seed0'}.json"
                        for target in TOY_NAMES]
            self.assertEqual([call.args[2] for call in run.call_args_list], expected)

    def test_named_summary_overwrite_preserves_other_runs(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser, default_path="both")
        args = parser.parse_args(["--hidden_size", "4", "--num_hidden_layers", "1",
                                  "--max_updates", "1", "--batch_size", "4", "--n_samples", "4"])

        def short_scan(bound, increment, max_steps):
            anchor, counts = step_counts(bound)
            return anchor, sorted({1, minimum_steps(bound)})

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            output = folder/"comparison.json"
            (folder/"linear").mkdir()
            (folder/"linear/model.pkl").write_bytes(b"another run's checkpoint")
            (folder/"summary.json").write_text("another run's summary")
            (folder/"notes.txt").write_text("keep this")
            with patch("flow_cert.experiment.step_counts", side_effect=short_scan), \
                    patch("flow_cert.experiment.plot_efficiency") as plot, redirect_stdout(StringIO()):
                run_experiment(Gaussian(), args, output, "test")
                summary = json.loads(output.read_text())
                self.assertEqual(summary["format"], 2)
                self.assertEqual(summary["config"]["name"], "comparison")
                self.assertEqual(summary["config"]["hidden_size"], 4)
                self.assertEqual(summary["config"]["act"], "tanh")
                self.assertEqual(summary["config"]["num_hidden_layers"], 1)
                self.assertEqual(summary["config"]["path"], "both")
                self.assertEqual([r["path"] for r in summary["results"]], ["linear", "sincos"])
                self.assertEqual(summary["tails"], [0., .001, .01])
                for result in summary["results"]:
                    self.assertEqual(result["bound_method"], "liplt")
                    self.assertLessEqual(result["bound"], result["spectral_product_bound"])
                    self.assertIn("initial_bounds", result["training"])
                    self.assertIn("spectral_product_bound", result["training"]["history"][0])
                    certified = [p for p in result["points"] if p["certified"]]
                    self.assertTrue(certified)
                    self.assertIn("minimum_steps", result)
                    self.assertEqual(len(certified[0]["surveys"]), 3)
                    self.assertIn("standard_error", certified[0]["efficiency"]["0.001"])
                args.path, args.batch_size, args.max_updates, args.n_samples = "linear", 3, 2, 6
                run_experiment(Gaussian(), args, output, "test")
                plot.assert_not_called()
            summary = json.loads(output.read_text())
            self.assertEqual(summary["config"]["batch_size"], 3)
            self.assertEqual(summary["results"][0]["training"]["updates"], 2)
            self.assertEqual([r["path"] for r in summary["results"]], ["linear"])
            self.assertEqual(summary["n_samples"], 6)
            self.assertEqual({str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()},
                             {"comparison.json", "summary.json", "notes.txt", "linear/model.pkl"})
            self.assertEqual((folder/"summary.json").read_text(), "another run's summary")
            self.assertEqual((folder/"notes.txt").read_text(), "keep this")
            self.assertEqual((folder/"linear/model.pkl").read_bytes(), b"another run's checkpoint")

    def test_invalid_settings_preserve_previous_results(self):
        parser = argparse.ArgumentParser()
        add_arguments(parser, default_path="linear")
        args = parser.parse_args(["--max_updates", "0"])
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp)/"summary.json"
            summary.write_text("previous results")
            with self.assertRaises(ValueError):
                run_experiment(Gaussian(), args, summary, "test")
            self.assertEqual(summary.read_text(), "previous results")
