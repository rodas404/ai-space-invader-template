"""Smoke and regression tests for figure generation in experiments.plots."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from experiments import plots

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestPlots(unittest.TestCase):
    def _assert_nonempty_svg(self, path: Path) -> None:
        self.assertTrue(path.is_file(), msg=f"Missing SVG: {path}")
        content = path.read_text(encoding="utf-8")
        self.assertGreater(len(content), 0)
        self.assertIn("<svg", content)

    def test_policy_label_and_color_fallbacks(self) -> None:
        self.assertEqual(plots.policy_label("random_long"), "Random (10m)")
        self.assertEqual(plots.policy_color("random_long"), plots.COLORS["random_long"])

        self.assertEqual(plots.policy_label("custom_policy_v2"), "Custom Policy V2")
        self.assertEqual(plots.policy_color("custom_policy_v2"), plots.FALLBACK_COLOR)

    def test_plot_evaluation_and_paired_scores_short_and_long(self) -> None:
        for eval_folder in ("evaluation", "evaluation_long"):
            with self.subTest(eval_folder=eval_folder), tempfile.TemporaryDirectory() as tmp:
                eval_dir = REPO_ROOT / "results" / eval_folder
                out_dir = Path(tmp)
                plots.plot_evaluation(eval_dir, out_dir)
                plots.plot_paired_scores(eval_dir, out_dir)
                self._assert_nonempty_svg(out_dir / "evaluation.svg")
                self._assert_nonempty_svg(out_dir / "paired_scores.svg")

    def test_plot_training_and_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            plots.plot_training(REPO_ROOT / "results" / "training", out_dir)
            plots.plot_collision(out_dir)
            self._assert_nonempty_svg(out_dir / "training.svg")
            self._assert_nonempty_svg(out_dir / "collision.svg")

    def test_plot_survival_full_and_single_seed_subset_and_errors(self) -> None:
        eval_dir = REPO_ROOT / "results" / "evaluation"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            plots.plot_survival(eval_dir, out_dir)
            self._assert_nonempty_svg(out_dir / "survival.svg")

        # Regression test: single game_seed produces a single Axes object; plot_survival must still iterate.
        with (eval_dir / "survival.csv").open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            fieldnames = list(reader.fieldnames or ())
            one_seed_rows = [row for row in reader if row["game_seed"] == "2100"]

        with tempfile.TemporaryDirectory() as tmp:
            subset_dir = Path(tmp) / "eval_one_seed"
            out_dir = Path(tmp) / "out"
            subset_dir.mkdir()
            out_dir.mkdir()
            with (subset_dir / "survival.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(one_seed_rows)

            plots.plot_survival(subset_dir, out_dir)
            self._assert_nonempty_svg(out_dir / "survival.svg")

        # Missing life_lost_steps column raises ValueError.
        with tempfile.TemporaryDirectory() as tmp:
            bad_dir = Path(tmp) / "bad_cols"
            out_dir = Path(tmp) / "out"
            bad_dir.mkdir()
            out_dir.mkdir()
            trimmed_fields = [col for col in fieldnames if col != "life_lost_steps"]
            with (bad_dir / "survival.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=trimmed_fields)
                writer.writeheader()
                writer.writerows([{col: row[col] for col in trimmed_fields} for row in one_seed_rows])
            with self.assertRaises(ValueError):
                plots.plot_survival(bad_dir, out_dir)

    def test_plot_survival_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            plots.plot_survival_holdout(REPO_ROOT / "results" / "survival_holdout", out_dir)
            self._assert_nonempty_svg(out_dir / "survival_holdout.svg")

    def test_plot_random_replication_both_schemas_and_invalid_schema(self) -> None:
        for rel_dir in (
            "results/random_replication_extended/evaluation",
            "results/random_replication/evaluation",
        ):
            with self.subTest(rel_dir=rel_dir), tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp)
                plots.plot_random_replication(REPO_ROOT / rel_dir, out_dir)
                self._assert_nonempty_svg(out_dir / "random_replication.svg")

        with tempfile.TemporaryDirectory() as tmp:
            bad_dir = Path(tmp) / "bad_rep"
            out_dir = Path(tmp) / "out"
            bad_dir.mkdir()
            out_dir.mkdir()
            (bad_dir / "summary.json").write_text(json.dumps({"unexpected": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                plots.plot_random_replication(bad_dir, out_dir)


if __name__ == "__main__":
    unittest.main()
