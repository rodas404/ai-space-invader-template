"""Smoke and regression tests for figure generation in experiments.plots."""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_plot_weight_swap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            plots.plot_weight_swap(
                REPO_ROOT / "results" / "weight_swap",
                out_dir,
                REPO_ROOT / "results" / "training",
                REPO_ROOT / "results" / "training_long",
            )
            self._assert_nonempty_svg(out_dir / "weight_swap.svg")

    def test_collision_svg_is_deterministic_across_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / "run1"
            d2 = Path(tmp) / "run2"
            d1.mkdir()
            d2.mkdir()
            plots.plot_collision(d1)
            plots.plot_collision(d2)
            self.assertEqual((d1 / "collision.svg").read_bytes(), (d2 / "collision.svg").read_bytes())

    def test_plot_survival_header_only_missing_life_lost_steps_raises(self) -> None:
        header = "policy,search_seed,agent_seed,max_steps,game_seed,score,waves_cleared,lives_lost,steps,stop_reason,first_life_lost_step\n"
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src"
            out_dir = Path(tmp) / "out"
            src_dir.mkdir()
            out_dir.mkdir()
            (src_dir / "survival.csv").write_text(header, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Regenerate survival.csv"):
                plots.plot_survival(src_dir, out_dir)

    def test_plot_random_replication_groups_non_contiguous_blocks(self) -> None:
        summary = {
            "new_pairs": {
                "search_seeds": [107, 117],
                "mean_difference_minutes": 10.0,
                "ci95": [1.0, 19.0],
            },
            "combined_pairs": {
                "search_seeds": [107, 37, 117, 47],
                "mean_difference_minutes": 8.0,
                "ci95": [0.5, 15.5],
                "difference_minutes_by_search_seed": {"107": 12.0, "37": 5.0, "117": 8.0, "47": 7.0},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            rep_dir = Path(tmp) / "rep"
            out_dir = Path(tmp) / "out"
            rep_dir.mkdir()
            out_dir.mkdir()
            (rep_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            plots.plot_random_replication(rep_dir, out_dir)
            self._assert_nonempty_svg(out_dir / "random_replication.svg")

    def test_main_overwrite_guard_and_file_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file_target = root / "not_a_dir"
            file_target.write_text("x", encoding="utf-8")
            with patch.object(sys, "argv", ["plots", "--output-dir", str(file_target)]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    plots.main()

            out_dir = root / "figs"
            out_dir.mkdir()
            (out_dir / "evaluation.svg").write_text("<svg/>", encoding="utf-8")
            with patch.object(sys, "argv", ["plots", "--output-dir", str(out_dir)]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    plots.main()


if __name__ == "__main__":
    unittest.main()
