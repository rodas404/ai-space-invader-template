"""Unit and regression tests for the experiment simulation, training, and summary modules."""

import csv
import json
import logging
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from agents.dummy_agent import DummyAgent
from agents.scripted_agent import ScriptedAgent
from agents.weighted_agent import WeightedAgent, Weights
from experiments import evaluate, random_replication, survival, train as train_mod
from experiments.common import (
    Policy,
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


if __name__ == "__main__":
    unittest.main()
