"""Unit and regression tests for the experiment simulation, training, and summary modules."""

import contextlib
import csv
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from agents.dummy_agent import DummyAgent
from agents.scripted_agent import ScriptedAgent
from agents.weighted_agent import WeightedAgent, Weights
from experiments import (
    episode as episode_mod,
    evaluate,
    random_replication,
    survival,
    train as train_mod,
    weight_swap,
)
from experiments.common import (
    Policy,
    infer_max_steps,
    load_policies,
    make_agent,
    read_episode_csv,
    write_csv,
)
from experiments.episode import apply_action, run_episode, run_episode_sync
from server.logic import SpaceInvaders

REPO_ROOT = Path(__file__).resolve().parents[1]
INT_COLUMNS = ("max_steps", "game_seed", "score", "waves_cleared", "lives_lost", "steps")
OPTIONAL_INT_COLUMNS = ("search_seed", "agent_seed", "first_life_lost_step")


class TestEpisodeModule(unittest.IsolatedAsyncioTestCase):
    async def test_run_episode_and_sync_reject_non_positive_args(self) -> None:
        for max_steps, fps in ((0, 30), (-1, 30), (10, 0), (10, -5)):
            with self.subTest(max_steps=max_steps, fps=fps):
                with self.assertRaises(ValueError):
                    run_episode_sync(WeightedAgent(), 42, max_steps=max_steps, fps=fps)
                with self.assertRaises(ValueError):
                    await run_episode(WeightedAgent(), 42, max_steps=max_steps, fps=fps)

    def test_apply_action_validation(self) -> None:
        game = SpaceInvaders(seed=42, fps=30)
        state = game.get_state()

        # None is a valid wait no-op.
        apply_action(game, state, None, 1)
        self.assertEqual(game.player_x, 5.0)

        # Action absent from valid_actions raises ValueError.
        with self.assertRaises(ValueError):
            apply_action(game, {**state, "valid_actions": []}, {"action": "shoot"}, 1)

        # Unknown action type even if present in valid_actions raises ValueError.
        bogus = {"action": "teleport"}
        with self.assertRaises(ValueError):
            apply_action(game, {**state, "valid_actions": [bogus]}, bogus, 2)

    async def test_async_and_sync_episode_parity(self) -> None:
        for agent_factory in (WeightedAgent, ScriptedAgent):
            with self.subTest(agent=agent_factory.__name__):
                async_res = await run_episode(agent_factory(), 42, max_steps=300)
                sync_res = run_episode_sync(agent_factory(), 42, max_steps=300)
                self.assertEqual(async_res, sync_res)

    def test_reusing_stateful_agents_matches_fresh_instances(self) -> None:
        for agent_factory in (WeightedAgent, ScriptedAgent):
            with self.subTest(agent=agent_factory.__name__):
                reused = agent_factory()
                run_episode_sync(reused, 42, max_steps=300)
                second_reused = run_episode_sync(reused, 7, max_steps=300)
                fresh = run_episode_sync(agent_factory(), 7, max_steps=300)
                self.assertEqual(second_reused, fresh)

    async def test_life_lost_tracking_matches_direct_simulation(self) -> None:
        logging.disable(logging.INFO)
        try:
            result = await run_episode(DummyAgent(seed=7), 42, max_steps=900)

            game = SpaceInvaders(seed=42, fps=30)
            replay_agent = DummyAgent(seed=7)
            initial_lives = game.lives
            lives_before = initial_lives
            expected_life_steps: list[int] = []
            for step in range(1, 901):
                state = game.get_state()
                replay_agent.current_state = state
                action = await replay_agent.deliberate()
                apply_action(game, state, action, step)
                game.update(1 / game.fps)
                expected_life_steps.extend([step] * (lives_before - game.lives))
                lives_before = game.lives
                if game.game_over:
                    break
        finally:
            logging.disable(logging.NOTSET)

        self.assertGreater(result.lives_lost, 0)
        self.assertEqual(result.life_lost_steps, tuple(expected_life_steps))
        self.assertEqual(result.first_life_lost_step, expected_life_steps[0])
        self.assertEqual(len(result.life_lost_steps), result.lives_lost)
        self.assertEqual(result.lives_lost, initial_lives - game.lives)

    def test_episode_cli_rejects_negative_seeds(self) -> None:
        for flag in ("--game-seed", "--agent-seed"):
            with self.subTest(flag=flag):
                with patch.object(sys, "argv", ["episode", flag, "-1"]):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        episode_mod.main()


class TestCommonModule(unittest.TestCase):
    def test_write_csv_rejects_empty_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                write_csv(Path(tmp) / "empty.csv", [])

    def test_read_episode_csv_parses_int_and_nullable_int_columns(self) -> None:
        for rel_path in ("results/evaluation/test.csv", "results/evaluation/survival.csv"):
            rows = read_episode_csv(REPO_ROOT / rel_path)
            self.assertGreater(len(rows), 0)
            seen_none: set[str] = set()
            seen_int: set[str] = set()
            for row in rows:
                for col in INT_COLUMNS:
                    self.assertIs(type(row[col]), int, msg=f"{rel_path} col={col}")
                for col in OPTIONAL_INT_COLUMNS:
                    val = row[col]
                    if val is None:
                        seen_none.add(col)
                    else:
                        self.assertIs(type(val), int, msg=f"{rel_path} col={col}")
                        seen_int.add(col)
            self.assertEqual(seen_none, set(OPTIONAL_INT_COLUMNS))
            self.assertEqual(seen_int, set(OPTIONAL_INT_COLUMNS))

    def test_make_agent_requires_weights_for_unknown_policy(self) -> None:
        with self.assertRaises(ValueError):
            make_agent(Policy("unknown_policy", search_seed=7, weights=None))

        self.assertIsInstance(make_agent(Policy("dummy")), DummyAgent)
        self.assertIsInstance(make_agent(Policy("scripted")), ScriptedAgent)
        self.assertIsInstance(make_agent(Policy("manual")), WeightedAgent)
        custom = make_agent(Policy("custom", search_seed=1, weights=Weights()))
        self.assertIsInstance(custom, WeightedAgent)

    def test_load_policies_include_baselines_flag(self) -> None:
        training_dir = REPO_ROOT / "results" / "training"
        long_dir = REPO_ROOT / "results" / "training_long"

        without_baselines = load_policies(training_dir, include_baselines=False)
        names_no_base = {policy.name for policy in without_baselines}
        self.assertTrue(names_no_base.isdisjoint({"dummy", "scripted", "manual"}))
        self.assertEqual(len(without_baselines), 9)

        both_without_baselines = load_policies(training_dir, long_dir, include_baselines=False)
        self.assertEqual(len(both_without_baselines), 18)
        self.assertTrue({p.name for p in both_without_baselines}.isdisjoint({"dummy", "scripted", "manual"}))

        with_baselines = load_policies(training_dir, include_baselines=True)
        self.assertEqual([p.name for p in with_baselines[:3]], ["dummy", "scripted", "manual"])

    def test_infer_max_steps_handles_missing_null_string_and_mixed_values(self) -> None:
        self.assertEqual(infer_max_steps([], 3600), 3600)
        self.assertEqual(infer_max_steps([{"steps": 100}], 3600), 3600)
        self.assertEqual(infer_max_steps([{"max_steps": None}, {"max_steps": ""}], 3600), 3600)
        self.assertEqual(infer_max_steps([{"max_steps": None}, {"max_steps": 1800}], 3600), 1800)
        res = infer_max_steps([{"max_steps": "3600"}], 120)
        self.assertIs(type(res), int)
        self.assertEqual(res, 3600)
        with self.assertRaises(ValueError):
            infer_max_steps([{"max_steps": 3600}, {"max_steps": 18000}], 3600)


class TestTrainModule(unittest.TestCase):
    def test_propose_weights_bounds_and_local_radius(self) -> None:
        rng = np.random.default_rng(123)
        for _ in range(50):
            weights = train_mod.propose_weights(rng)
            self.assertEqual(weights.alignment, 1.0)
            for name, (lower, upper) in train_mod.WEIGHT_RANGES.items():
                val = getattr(weights, name)
                self.assertGreaterEqual(val, lower)
                self.assertLessEqual(val, upper)

        center = Weights(danger=2.1, shoot_opportunity=3.0, movement_cost=0.84)
        for _ in range(50):
            local = train_mod.propose_weights(rng, center=center)
            self.assertEqual(local.alignment, 1.0)
            for name, (lower, upper) in train_mod.WEIGHT_RANGES.items():
                val = getattr(local, name)
                radius = 0.1 * (upper - lower)
                self.assertGreaterEqual(val, max(lower, getattr(center, name) - radius))
                self.assertLessEqual(val, min(upper, getattr(center, name) + radius))

    def test_differential_candidate_donors_forced_crossover_and_clamping(self) -> None:
        population = [
            train_mod.Trial(i, Weights(danger=2.0 + i * 2.0, shoot_opportunity=0.5 + i * 0.5, movement_cost=0.05 + i * 0.08), float(i), 100)
            for i in range(train_mod.DE_POPULATION_SIZE)
        ]
        # Give index 0 extreme high values and index 1 extreme low values, with index 7 as best.
        population[0] = train_mod.Trial(0, Weights(danger=24.0, shoot_opportunity=6.0, movement_cost=0.85), 1.0, 100)
        population[1] = train_mod.Trial(1, Weights(danger=2.0, shoot_opportunity=0.5, movement_cost=0.05), 2.0, 100)
        population[7] = train_mod.Trial(7, Weights(danger=23.5, shoot_opportunity=5.9, movement_cost=0.84), 99.0, 100)

        class ForcedCrossoverRng:
            def __init__(self) -> None:
                self.recorded_donors: list[int] | None = None
                self.replace_flag: bool | None = None

            def choice(self, donors: list[int], size: int, replace: bool) -> np.ndarray:
                self.recorded_donors = list(donors)
                self.replace_flag = replace
                return np.array([0, 1])

            def random(self, n: int) -> np.ndarray:
                # Never crosses via DE_CROSSOVER_RATE on its own.
                return np.full(n, 0.99)

            def integers(self, n: int) -> int:
                # Force crossover on dimension 1 (shoot_opportunity).
                return 1

        target = 3
        fake_rng = ForcedCrossoverRng()
        candidate = train_mod.differential_candidate(fake_rng, population, target)  # type: ignore[arg-type]
        self.assertIsNotNone(fake_rng.recorded_donors)
        assert fake_rng.recorded_donors is not None
        self.assertNotIn(7, fake_rng.recorded_donors)
        self.assertNotIn(target, fake_rng.recorded_donors)
        self.assertFalse(fake_rng.replace_flag)

        # Non-crossed dimensions keep target's values; forced dimension mutates and clamps to upper bound.
        self.assertEqual(candidate.danger, population[target].weights.danger)
        self.assertEqual(candidate.movement_cost, population[target].weights.movement_cost)
        self.assertEqual(candidate.shoot_opportunity, train_mod.WEIGHT_RANGES["shoot_opportunity"][1])

        # Also test clamping across many random draws with real Generator.
        real_rng = np.random.default_rng(77)
        for target_idx in range(len(population)):
            drawn = train_mod.differential_candidate(real_rng, population, target_idx)
            for name, (lower, upper) in train_mod.WEIGHT_RANGES.items():
                self.assertGreaterEqual(getattr(drawn, name), lower)
                self.assertLessEqual(getattr(drawn, name), upper)

    def test_train_validates_arguments(self) -> None:
        bad_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
            ((1, 7, 10), {"method": "grid"}),
            ((0, 7, 10), {"method": "random"}),
            ((1, 7, 0), {"method": "random"}),
            ((1, -1, 10), {"method": "random"}),
            ((1, 7, 10), {"method": "random", "workers": 0}),
            ((train_mod.DE_POPULATION_SIZE, 7, 10), {"method": "de"}),
        ]
        for args, kwargs in bad_calls:
            with self.subTest(args=args, kwargs=kwargs):
                with self.assertRaises(ValueError):
                    train_mod.train(*args, **kwargs)

    def test_train_workers_1_and_2_produce_identical_results(self) -> None:
        winner_1, trials_1 = train_mod.train(2, 7, 120, method="random", workers=1)
        winner_2, trials_2 = train_mod.train(2, 7, 120, method="random", workers=2)
        self.assertEqual(winner_1, winner_2)
        self.assertEqual(trials_1, trials_2)

    def test_validation_tie_breaking_favors_manual_candidate_zero(self) -> None:
        def fake_measure(weights: Weights, seeds: Any, max_steps: int, executor: Any = None) -> tuple[float, int]:
            if tuple(seeds) == tuple(train_mod.TRAIN_SEEDS):
                # Give non-manual candidates higher training scores than candidate 0.
                return (10.0 if weights == Weights() else 100.0), 1000
            # Return identical validation scores for every finalist.
            return 250.0, 500

        with patch.object(train_mod, "measure", side_effect=fake_measure):
            winner, trials = train_mod.train(2, 7, 120, method="random", workers=1)

        self.assertEqual(winner.candidate, 0)
        self.assertEqual(winner.weights, Weights())
        self.assertEqual(trials[1].train_score, 100.0)
        self.assertEqual(trials[0].validation_score, 250.0)

    def test_train_cli_rejects_file_output_dir_and_existing_outputs_before_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file_target = root / "not_a_dir"
            file_target.write_text("x", encoding="utf-8")

            with patch.object(train_mod, "train", side_effect=AssertionError("train() should not run")):
                with patch.object(sys, "argv", ["train", "--output-dir", str(file_target)]):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        train_mod.main()

                out_dir = root / "out"
                out_dir.mkdir()
                (out_dir / "weights.json").write_text("{}", encoding="utf-8")
                with patch.object(sys, "argv", ["train", "--output-dir", str(out_dir)]):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        train_mod.main()


class TestEvaluateModule(unittest.TestCase):
    def test_summarize_test_single_game_seed_and_empty_error(self) -> None:
        with self.assertRaises(ValueError):
            evaluate.summarize_test([])

        rows = [
            {
                "policy": "manual",
                "search_seed": None,
                "agent_seed": None,
                "max_steps": 120,
                "game_seed": 2100,
                "score": 100,
                "waves_cleared": 1,
                "lives_lost": 0,
                "steps": 120,
                "stop_reason": "max_steps",
                "first_life_lost_step": None,
                "life_lost_steps": "",
            },
            {
                "policy": "random",
                "search_seed": 7,
                "agent_seed": None,
                "max_steps": 120,
                "game_seed": 2100,
                "score": 120,
                "waves_cleared": 1,
                "lives_lost": 0,
                "steps": 120,
                "stop_reason": "max_steps",
                "first_life_lost_step": None,
                "life_lost_steps": "",
            },
        ]
        summary = evaluate.summarize_test(rows)
        self.assertEqual(summary["game_seeds"], [2100])
        self.assertEqual(summary["policies"]["manual"]["score"]["std_across_game_seeds"], 0.0)
        self.assertEqual(summary["policies"]["random"]["score"]["std_across_game_seeds"], 0.0)
        self.assertEqual(summary["std_score_by_search_run"]["random"]["7"], 0.0)

    def test_dynamic_search_seed_loading_and_summarization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            train_dir = Path(tmp) / "training"
            for method in ("random", "local", "de"):
                seed_dir = train_dir / method / "99"
                seed_dir.mkdir(parents=True)
                (seed_dir / "weights.json").write_text(
                    json.dumps({"danger": 8.0, "shoot_opportunity": 2.0, "alignment": 1.0, "movement_cost": 0.35}),
                    encoding="utf-8",
                )
            policies = load_policies(train_dir, include_baselines=False, search_seeds=(99,))
            self.assertEqual(len(policies), 3)
            self.assertTrue(all(p.search_seed == 99 for p in policies))

        rows = []
        for seed in (2100, 2101):
            rows.append(
                {
                    "policy": "manual",
                    "search_seed": None,
                    "agent_seed": None,
                    "max_steps": 120,
                    "game_seed": seed,
                    "score": 100 + (seed - 2100) * 10,
                    "waves_cleared": 1,
                    "lives_lost": 0,
                    "steps": 120,
                    "stop_reason": "max_steps",
                    "first_life_lost_step": None,
                    "life_lost_steps": "",
                }
            )
            rows.append(
                {
                    "policy": "random",
                    "search_seed": 99,
                    "agent_seed": None,
                    "max_steps": 120,
                    "game_seed": seed,
                    "score": 110 + (seed - 2100) * 20,
                    "waves_cleared": 1,
                    "lives_lost": 0,
                    "steps": 120,
                    "stop_reason": "max_steps",
                    "first_life_lost_step": None,
                    "life_lost_steps": "",
                }
            )
        summary = evaluate.summarize_test(rows)
        self.assertIn("99", summary["mean_score_by_search_run"]["random"])
        self.assertIn("99", summary["std_score_by_search_run"]["random"])
        self.assertEqual(summary["mean_score_by_search_run"]["random"]["99"], 120)

    def test_baseline_contrasts_pair_game_seeds_and_adjust_six_intervals(self) -> None:
        rows = read_episode_csv(REPO_ROOT / "results/evaluation/test.csv")
        summary = evaluate.summarize_test(list(reversed(rows)))
        contrasts = summary["paired_baseline_differences"]
        self.assertEqual(len(contrasts), 6)
        indices = np.random.default_rng(2026).integers(30, size=(10000, 30))
        games = {(r["policy"], r["game_seed"]): r for r in rows if r["policy"] in ("manual", "scripted", "dummy")}
        for contrast in contrasts:
            ref, metric = contrast["reference"], contrast["metric"]
            with self.subTest(reference=ref, metric=metric):
                delta = np.array([games["manual", s][metric] - games[ref, s][metric] for s in range(2100, 2130)])
                expected = np.quantile(delta[indices].mean(axis=1), [0.025 / 6, 1 - 0.025 / 6])
                self.assertAlmostEqual(contrast["mean_difference"], delta.mean())
                np.testing.assert_allclose(contrast["ci95_bonferroni"], expected)

    def test_committed_evaluation_and_long_summaries_match_csvs(self) -> None:
        for folder in ("evaluation", "evaluation_long"):
            with self.subTest(folder=folder):
                base = REPO_ROOT / "results" / folder
                test_rows = read_episode_csv(base / "test.csv")
                survival_rows = read_episode_csv(base / "survival.csv")
                recomputed = evaluate.summarize_test(test_rows)
                recomputed["survival"] = evaluate.summarize_survival(survival_rows)
                committed = json.loads((base / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(recomputed, committed)

    def test_partial_long_cohort_and_empty_survival(self) -> None:
        long_rows = read_episode_csv(REPO_ROOT / "results" / "evaluation_long" / "test.csv")
        subset = [row for row in long_rows if row["policy"] in ("manual", "random", "random_long")]
        summary = evaluate.summarize_test(subset)
        pairs = {(row["policy"], row["reference"]) for row in summary["paired_score_differences"]}
        self.assertEqual(pairs, {("random_long", "manual"), ("random_long", "random")})

        with self.assertRaises(ValueError):
            evaluate.summarize_survival([])

    def test_cli_survival_only_overwrite_guard_file_output_dir_and_max_steps(self) -> None:
        train_dir = REPO_ROOT / "results" / "training"
        src_test = REPO_ROOT / "results" / "evaluation" / "test.csv"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file_target = root / "file_target"
            file_target.write_text("x", encoding="utf-8")

            with patch.object(evaluate, "run_phase", side_effect=AssertionError("run_phase should not run")):
                with patch.object(sys, "argv", ["evaluate", "--training-dir", str(train_dir), "--output-dir", str(file_target)]):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        evaluate.main()

                out_dir = root / "eval"
                out_dir.mkdir()
                shutil.copy2(src_test, out_dir / "test.csv")
                (out_dir / "survival.csv").write_text("placeholder\n", encoding="utf-8")
                (out_dir / "summary.json").write_text("{}", encoding="utf-8")
                with patch.object(
                    sys,
                    "argv",
                    ["evaluate", "--training-dir", str(train_dir), "--output-dir", str(out_dir), "--survival-only"],
                ):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        evaluate.main()

                bad_dir = root / "bad_steps"
                bad_dir.mkdir()
                with src_test.open(newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    fieldnames = list(reader.fieldnames or ())
                    bad_rows = [{**row, "max_steps": "120"} for row in reader]
                write_csv(bad_dir / "test.csv", bad_rows)
                with patch.object(
                    sys,
                    "argv",
                    ["evaluate", "--training-dir", str(train_dir), "--output-dir", str(bad_dir), "--survival-only"],
                ):
                    with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                        evaluate.main()


class TestSurvivalModule(unittest.TestCase):
    def test_empty_rows_rejected(self) -> None:
        with self.assertRaises(ValueError):
            survival.summarize([])
        with self.assertRaises(ValueError):
            survival.summarize_by_search_seed([])

    def test_committed_survival_holdout_summary_and_analysis_reproduced(self) -> None:
        base = REPO_ROOT / "results" / "survival_holdout"
        rows = read_episode_csv(base / "survival.csv")

        recomputed_summary = survival.summarize(rows)
        committed_summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(recomputed_summary, committed_summary)

        recomputed_analysis = survival.summarize_by_search_seed(rows)
        with (base / "search_seed_analysis.csv").open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            committed_analysis = list(reader)
            expected_columns = reader.fieldnames

        self.assertEqual(len(recomputed_analysis), len(committed_analysis))
        self.assertEqual(list(recomputed_analysis[0]), expected_columns)
        for computed_row, expected_row in zip(recomputed_analysis, committed_analysis):
            for col in expected_columns or ():
                if col == "method":
                    self.assertEqual(computed_row[col], expected_row[col])
                elif col in (
                    "search_seed",
                    "game_seed_start",
                    "game_seed_end",
                    "paired_games",
                    "bootstrap_seed",
                    "bootstrap_samples",
                    "bonferroni_comparisons",
                    "wins",
                    "ties",
                    "losses",
                ):
                    self.assertEqual(computed_row[col], int(expected_row[col]))
                else:
                    self.assertAlmostEqual(computed_row[col], float(expected_row[col]), places=12)

    def test_duplicate_rows_rejected_and_two_minute_only_returns_empty_analysis(self) -> None:
        holdout_rows = read_episode_csv(REPO_ROOT / "results" / "survival_holdout" / "survival.csv")
        dup_rows = [*holdout_rows, dict(holdout_rows[0])]
        with self.assertRaises(ValueError):
            survival.summarize(dup_rows)
        with self.assertRaises(ValueError):
            survival.summarize_by_search_seed(dup_rows)

        eval_survival = read_episode_csv(REPO_ROOT / "results" / "evaluation" / "survival.csv")
        self.assertEqual(survival.summarize_by_search_seed(eval_survival), [])


class TestWeightSwapModule(unittest.TestCase):
    def test_swap_policies_include_both_trained_agents(self) -> None:
        results = REPO_ROOT / "results"
        policies = weight_swap.swap_policies(results / "training", results / "training_long")
        self.assertEqual(len(policies), 24)
        by_key = {(policy.search_seed, policy.name): policy.weights for policy in policies}
        for seed in (7, 17, 27):
            for config, directory in (("SSS", "training"), ("LLL", "training_long")):
                saved = json.loads((results / directory / "random" / str(seed) / "weights.json").read_text())
                self.assertEqual(by_key[seed, f"swap_{config}"], Weights(**saved))

        short, long = Weights(1.0, 2.0, 1.0, 3.0), Weights(10.0, 20.0, 1.0, 30.0)
        self.assertEqual(weight_swap.swap_weights(short, long, "LSS"), Weights(10.0, 2.0, 1.0, 3.0))
        self.assertEqual(weight_swap.swap_weights(short, long, "SLS"), Weights(1.0, 20.0, 1.0, 3.0))
        self.assertEqual(weight_swap.swap_weights(short, long, "SSL"), Weights(1.0, 2.0, 1.0, 30.0))
        with self.assertRaises(ValueError):
            weight_swap.swap_weights(short, long, "XSS")

    def test_effects_recover_known_values(self) -> None:
        # survival = 10 + 4 danger + 1 shoot + 6 movement - 3 danger * movement
        danger, shoot, movement = np.meshgrid([0, 1], [0, 1], [0, 1], indexing="ij")
        minutes = 10 + 4 * danger + shoot + 6 * movement - 3 * danger * movement
        deltas = weight_swap.effect_deltas(np.repeat(minutes[..., None], 5, axis=-1).astype(float))
        expected = {"danger": 2.5, "shoot_opportunity": 1.0, "movement_cost": 4.5, "danger_x_movement_cost": -3.0}
        self.assertEqual(list(deltas), list(expected))
        for name, value in expected.items():
            np.testing.assert_allclose(deltas[name], np.full(5, value))

    def test_committed_summary_reproduced_and_incomplete_rows_rejected(self) -> None:
        base = REPO_ROOT / "results" / "weight_swap"
        rows = read_episode_csv(base / "survival.csv")
        self.assertEqual(weight_swap.summarize(rows), json.loads((base / "summary.json").read_text(encoding="utf-8")))
        for bad_rows in ([], rows[:-1], [*rows, rows[0]], [*rows[:-1], rows[0]]):
            with self.assertRaises(ValueError):
                weight_swap.summarize(bad_rows)


class TestRandomReplicationModule(unittest.TestCase):
    def test_prior_rows_casts_types_and_validates_coverage_and_max_steps(self) -> None:
        src_test = REPO_ROOT / "results" / "random_replication" / "evaluation" / "test.csv"
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp)
            dst_test = eval_dir / "test.csv"
            shutil.copy2(src_test, dst_test)

            valid = random_replication.prior_rows(
                eval_dir,
                "test",
                expected_max_steps=random_replication.TEST_STEPS,
            )
            expected_count = len(random_replication.GAME_SEEDS) * (1 + 2 * len(random_replication.REPLICATION_SEEDS))
            self.assertEqual(len(valid), expected_count)
            self.assertTrue(all(type(row["max_steps"]) is int for row in valid))
            self.assertTrue(
                all(row["search_seed"] is None if row["policy"] == "manual" else type(row["search_seed"]) is int for row in valid)
            )

            # Mismatched expected_max_steps raises ValueError.
            with self.assertRaises(ValueError):
                random_replication.prior_rows(eval_dir, "test", expected_max_steps=999)

            with dst_test.open(newline="", encoding="utf-8") as file:
                raw_rows = list(csv.DictReader(file))
                fieldnames = list(raw_rows[0])

            # Missing row raises ValueError.
            missing_dir = Path(tmp) / "missing"
            missing_dir.mkdir()
            with (missing_dir / "test.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(raw_rows[:-1])
            with self.assertRaises(ValueError):
                random_replication.prior_rows(missing_dir, "test")

            # Duplicate row raises ValueError.
            dup_dir = Path(tmp) / "dup"
            dup_dir.mkdir()
            with (dup_dir / "test.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows([*raw_rows, raw_rows[0]])
            with self.assertRaises(ValueError):
                random_replication.prior_rows(dup_dir, "test")

    def test_committed_random_replication_summaries_reproduced(self) -> None:
        rep_root = REPO_ROOT / "results" / "random_replication"
        rep_eval = rep_root / "evaluation"
        recomputed_rep = random_replication.summarize(
            read_episode_csv(rep_eval / "test.csv"),
            read_episode_csv(rep_eval / "survival.csv"),
            root=rep_root,
        )
        committed_rep = json.loads((rep_eval / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(recomputed_rep, committed_rep)

        ext_root = REPO_ROOT / "results" / "random_replication_extended"
        ext_eval = ext_root / "evaluation"
        recomputed_ext = random_replication.summarize_extended(
            read_episode_csv(ext_eval / "test.csv"),
            read_episode_csv(ext_eval / "survival.csv"),
            extended_root=ext_root,
        )
        committed_ext = json.loads((ext_eval / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(recomputed_ext, committed_ext)

    def test_rejects_duplicate_rows_and_mismatched_game_seeds(self) -> None:
        ext_root = REPO_ROOT / "results" / "random_replication_extended"
        ext_eval = ext_root / "evaluation"
        test_rows = read_episode_csv(ext_eval / "test.csv")
        surv_rows = read_episode_csv(ext_eval / "survival.csv")

        with self.assertRaises(ValueError):
            random_replication.paired_differences([*surv_rows, dict(surv_rows[-1])], "steps")
        with self.assertRaises(ValueError):
            random_replication.summarize_extended(test_rows, [*surv_rows, dict(surv_rows[-1])], extended_root=ext_root)
        with self.assertRaises(ValueError):
            random_replication.summarize_extended([*test_rows, dict(test_rows[-1])], surv_rows, extended_root=ext_root)

        dropped_seed_test = [row for row in test_rows if row["game_seed"] != 2400]
        with self.assertRaises(ValueError):
            random_replication.summarize_extended(dropped_seed_test, surv_rows, extended_root=ext_root)

    def test_cli_from_csv_dir_works_outside_repo_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            orig_cwd = Path.cwd()
            try:
                os.chdir(tmp_path)
                for extra_args, rel_eval in (
                    ([], "results/random_replication/evaluation"),
                    (["--extended"], "results/random_replication_extended/evaluation"),
                ):
                    out_dir = tmp_path / rel_eval.replace("/", "_")
                    src_eval = REPO_ROOT / rel_eval
                    with patch.object(
                        sys,
                        "argv",
                        [
                            "random_replication",
                            *extra_args,
                            "--from-csv-dir",
                            str(src_eval),
                            "--output-dir",
                            str(out_dir),
                        ],
                    ):
                        random_replication.main()
                    self.assertEqual(
                        (out_dir / "summary.json").read_text(encoding="utf-8"),
                        (src_eval / "summary.json").read_text(encoding="utf-8"),
                    )
            finally:
                os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
