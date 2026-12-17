"""Unit and parity tests for WeightedAgent, Weights validation, and ScriptedAgent."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agents import scripted_agent, weighted_agent
from agents.scripted_agent import ScriptedAgent
from agents.weighted_agent import WeightedAgent, Weights, load_weights
from experiments.common import read_episode_csv
from experiments.episode import EpisodeResult, run_episode, run_episode_sync
from server.logic import SpaceInvaders

REPO_ROOT = Path(__file__).resolve().parents[1]
MOVE_WEST = {"action": "move", "direction": "WEST"}
MOVE_EAST = {"action": "move", "direction": "EAST"}
SHOOT = {"action": "shoot"}


def _make_state(
    *,
    player_x: float = 5.0,
    aliens: list[dict[str, Any]] | None = None,
    valid_actions: list[dict[str, str]] | None = None,
    game_over: bool = False,
    wave: int = 1,
    lives: int = 3,
) -> dict[str, Any]:
    return {
        "width": 11,
        "height": 11,
        "player_x": player_x,
        "player_y": 0.0,
        "lives": lives,
        "wave": wave,
        "score": 0,
        "high_score": 0,
        "game_over": game_over,
        "lasers": [],
        "aliens": [] if aliens is None else aliens,
        "valid_actions": [MOVE_WEST, MOVE_EAST, SHOOT] if valid_actions is None else valid_actions,
    }


def _make_alien(
    index: int,
    x: float,
    y: float,
    *,
    is_diving: bool = False,
    active: bool = True,
) -> dict[str, Any]:
    return {
        "index": index,
        "x": x,
        "y": y,
        "is_diving": is_diving,
        "active": active,
    }


class TestWeightsValidation(unittest.TestCase):
    def test_default_construction_and_zero_weights(self) -> None:
        defaults = Weights()
        self.assertEqual(defaults.danger, 8.0)
        self.assertEqual(defaults.shoot_opportunity, 2.0)
        self.assertEqual(defaults.alignment, 1.0)
        self.assertEqual(defaults.movement_cost, 0.35)

        zeros = Weights(danger=0, shoot_opportunity=0.0, alignment=0, movement_cost=0.0)
        self.assertEqual(zeros.danger, 0)
        self.assertEqual(zeros.movement_cost, 0.0)

    def test_rejects_invalid_weight_values(self) -> None:
        invalid_values: list[Any] = [
            float("nan"),
            float("inf"),
            float("-inf"),
            -0.001,
            -1,
            True,
            False,
            "1.0",
            "nan",
            None,
        ]
        for field_name in ("danger", "shoot_opportunity", "alignment", "movement_cost"):
            for bad_value in invalid_values:
                with self.subTest(field=field_name, value=bad_value):
                    with self.assertRaises(ValueError):
                        Weights(**{field_name: bad_value})

    def test_load_weights_from_committed_file(self) -> None:
        path = REPO_ROOT / "results" / "training" / "random" / "7" / "weights.json"
        expected = json.loads(path.read_text(encoding="utf-8"))
        loaded = load_weights(path)
        self.assertEqual(loaded, Weights(**expected))

    def test_load_weights_rejects_invalid_json_shapes_keys_and_values(self) -> None:
        valid_payload = {
            "danger": 8.0,
            "shoot_opportunity": 2.0,
            "alignment": 1.0,
            "movement_cost": 0.35,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            for name, raw_text in (
                ("list.json", "[8.0, 2.0, 1.0, 0.35]"),
                ("int.json", "42"),
                ("string.json", '"weights"'),
                ("null.json", "null"),
                ("missing_key.json", json.dumps({"danger": 8.0, "shoot_opportunity": 2.0, "alignment": 1.0})),
                ("extra_key.json", json.dumps({**valid_payload, "extra": 1.0})),
                (
                    "missing_and_extra.json",
                    json.dumps({"danger": 8.0, "shoot_opportunity": 2.0, "alignment": 1.0, "extra": 1.0}),
                ),
                ("negative.json", json.dumps({**valid_payload, "danger": -0.1})),
                ("bool.json", json.dumps({**valid_payload, "alignment": True})),
                ("false_bool.json", json.dumps({**valid_payload, "alignment": False})),
                ("string_value.json", json.dumps({**valid_payload, "movement_cost": "0.35"})),
                ("null_value.json", json.dumps({**valid_payload, "shoot_opportunity": None})),
                ("nan_value.json", '{"danger": NaN, "shoot_opportunity": 2.0, "alignment": 1.0, "movement_cost": 0.35}'),
                (
                    "inf_value.json",
                    '{"danger": Infinity, "shoot_opportunity": 2.0, "alignment": 1.0, "movement_cost": 0.35}',
                ),
                (
                    "neginf_value.json",
                    '{"danger": -Infinity, "shoot_opportunity": 2.0, "alignment": 1.0, "movement_cost": 0.35}',
                ),
                ("malformed.json", "{bad json"),
            ):
                with self.subTest(case=name):
                    path = root / name
                    path.write_text(raw_text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_weights(path)


class TestWeightedAgent(unittest.IsolatedAsyncioTestCase):
    def test_tie_breaking_prefers_wait_when_tied_or_highest(self) -> None:
        zero_agent = WeightedAgent(Weights(danger=0.0, shoot_opportunity=0.0, alignment=0.0, movement_cost=0.0))
        state = _make_state(player_x=5.0, aliens=[_make_alien(0, 5.0, 8.0)], valid_actions=[MOVE_WEST, MOVE_EAST, SHOOT])
        self.assertIsNone(zero_agent.select_action(state))

        default_agent = WeightedAgent()
        no_shoot_state = _make_state(
            player_x=5.0,
            aliens=[_make_alien(0, 5.0, 8.0)],
            valid_actions=[MOVE_WEST, MOVE_EAST],
        )
        self.assertIsNone(default_agent.select_action(no_shoot_state))

    def test_dive_targets_track_y_le_3_persist_across_frames_and_reset(self) -> None:
        agent = WeightedAgent()

        # Diving alien above y=3 is not tracked in dive_targets.
        high_dive_state = _make_state(
            player_x=5.0,
            aliens=[_make_alien(3, 5.0, 3.1, is_diving=True)],
        )
        agent.select_action(high_dive_state)
        self.assertEqual(agent.dive_targets, {})

        # Once y <= 3, initial player_x (5.0) is recorded.
        first_threat_state = _make_state(
            player_x=5.0,
            aliens=[_make_alien(3, 5.0, 3.0, is_diving=True)],
        )
        agent.select_action(first_threat_state)
        self.assertEqual(agent.dive_targets, {3: 5.0})

        # On a subsequent frame after moving to x=4.0, target_x stays 5.0 (not updated to 4.0).
        # Even if alien["x"] is placed far away (9.0), target_x=5.0 makes EAST (next_x=5.0) dangerous.
        persisted_state = _make_state(
            player_x=4.0,
            aliens=[_make_alien(3, 9.0, 1.0, is_diving=True), _make_alien(7, 4.0, 8.0)],
            valid_actions=[MOVE_WEST, MOVE_EAST],
        )
        persisted_action = agent.select_action(persisted_state)
        self.assertEqual(agent.dive_targets, {3: 5.0})
        self.assertNotEqual(persisted_action, MOVE_EAST)

        # When the dive clears, dive_targets drops that alien.
        cleared_state = _make_state(player_x=4.0, aliens=[_make_alien(3, 4.0, 8.0, is_diving=False)])
        agent.select_action(cleared_state)
        self.assertEqual(agent.dive_targets, {})

        # Re-populate, then verify game_over and explicit reset() clear dive_targets.
        agent.select_action(_make_state(player_x=6.0, aliens=[_make_alien(2, 6.0, 2.0, is_diving=True)]))
        self.assertEqual(agent.dive_targets, {2: 6.0})
        self.assertIsNone(
            agent.select_action(_make_state(player_x=6.0, aliens=[_make_alien(2, 6.0, 2.0, is_diving=True)], game_over=True))
        )
        self.assertEqual(agent.dive_targets, {})

        agent.select_action(_make_state(player_x=6.0, aliens=[_make_alien(2, 6.0, 2.0, is_diving=True)]))
        self.assertEqual(agent.dive_targets, {2: 6.0})
        agent.reset()
        self.assertEqual(agent.dive_targets, {})

    def test_feature_scoring_shoot_alignment_movement_and_danger(self) -> None:
        # shoot_opportunity rewards aligned shots; zero weight falls back to wait tie-break.
        aligned = _make_state(player_x=5.0, aliens=[_make_alien(0, 5.0, 8.0)], valid_actions=[MOVE_WEST, MOVE_EAST, SHOOT])
        shooter = WeightedAgent(Weights(danger=0.0, shoot_opportunity=2.0, alignment=1.0, movement_cost=0.35))
        self.assertEqual(shooter.select_action(aligned), SHOOT)

        non_shooter = WeightedAgent(Weights(danger=0.0, shoot_opportunity=0.0, alignment=1.0, movement_cost=0.35))
        self.assertIsNone(non_shooter.select_action(aligned))

        # Unaligned shoot (>= 0.8 away) gives zero shoot_opportunity.
        off_target = _make_state(player_x=5.0, aliens=[_make_alien(0, 6.0, 8.0)], valid_actions=[MOVE_WEST, MOVE_EAST, SHOOT])
        no_align = WeightedAgent(Weights(danger=0.0, shoot_opportunity=5.0, alignment=0.0, movement_cost=0.35))
        self.assertIsNone(no_align.select_action(off_target))

        # alignment vs movement_cost: moving toward alien beats waiting iff alignment > movement_cost.
        chase_state = _make_state(player_x=5.0, aliens=[_make_alien(0, 7.0, 8.0)], valid_actions=[MOVE_WEST, MOVE_EAST])
        mover = WeightedAgent(Weights(danger=0.0, shoot_opportunity=0.0, alignment=1.0, movement_cost=0.35))
        self.assertEqual(mover.select_action(chase_state), MOVE_EAST)

        costly_mover = WeightedAgent(Weights(danger=0.0, shoot_opportunity=0.0, alignment=1.0, movement_cost=1.5))
        self.assertIsNone(costly_mover.select_action(chase_state))

        # Low diving threat overrides shoot_opportunity.
        threat_state = _make_state(
            player_x=5.0,
            aliens=[_make_alien(0, 5.0, 0.2, is_diving=True)],
            valid_actions=[MOVE_WEST, MOVE_EAST, SHOOT],
        )
        action = WeightedAgent().select_action(threat_state)
        self.assertIn(action, (MOVE_WEST, MOVE_EAST))

    async def test_select_action_matches_deliberate_and_committed_manual_csv_parity(self) -> None:
        sync_agent = WeightedAgent()
        async_agent = WeightedAgent()
        game = SpaceInvaders(seed=2100, fps=30)
        for _ in range(250):
            state = game.get_state()
            async_agent.current_state = state
            sync_action = sync_agent.select_action(state)
            async_action = await async_agent.deliberate()
            self.assertEqual(sync_action, async_action)
            self.assertEqual(sync_agent.dive_targets, async_agent.dive_targets)
            if sync_action is not None:
                if sync_action["action"] == "move":
                    game.move_player(sync_action["direction"])
                else:
                    game.shoot_laser()
            game.update(1 / game.fps)

        rows = read_episode_csv(REPO_ROOT / "results" / "evaluation" / "test.csv")
        expected = next(row for row in rows if row["policy"] == "manual" and row["game_seed"] == 2100)
        expected_life_steps = tuple(int(step) for step in expected["life_lost_steps"].split(";") if step)

        sync_result = run_episode_sync(WeightedAgent(), 2100, max_steps=expected["max_steps"])
        async_result = await run_episode(WeightedAgent(), 2100, max_steps=expected["max_steps"])
        self.assertEqual(sync_result, async_result)
        self.assertEqual(
            sync_result,
            EpisodeResult(
                game_seed=2100,
                score=expected["score"],
                waves_cleared=expected["waves_cleared"],
                lives_lost=expected["lives_lost"],
                steps=expected["steps"],
                stop_reason=expected["stop_reason"],
                first_life_lost_step=expected["first_life_lost_step"],
                life_lost_steps=expected_life_steps,
            ),
        )

    def test_main_cli_parsing_with_mocked_run(self) -> None:
        captured: list[WeightedAgent] = []

        async def fake_run(self: WeightedAgent) -> None:
            captured.append(self)

        with patch.object(WeightedAgent, "run", fake_run):
            with patch.object(sys, "argv", ["weighted_agent"]):
                weighted_agent.main()

            weights_path = REPO_ROOT / "results" / "training" / "random" / "7" / "weights.json"
            with patch.object(
                sys,
                "argv",
                ["weighted_agent", "--weights", str(weights_path), "-u", "ws://127.0.0.1:9999/ws"],
            ):
                weighted_agent.main()

            with patch.object(
                sys,
                "argv",
                ["weighted_agent", "--uri", "ws://example.invalid:7777/ws"],
            ):
                weighted_agent.main()

        self.assertEqual(len(captured), 3)
        self.assertEqual(captured[0].weights, Weights())
        self.assertEqual(captured[0].server_uri, weighted_agent.DEFAULT_SERVER_URI)
        self.assertEqual(captured[1].weights, load_weights(weights_path))
        self.assertEqual(captured[1].server_uri, "ws://127.0.0.1:9999/ws")
        self.assertEqual(captured[2].weights, Weights())
        self.assertEqual(captured[2].server_uri, "ws://example.invalid:7777/ws")


class TestScriptedAgent(unittest.IsolatedAsyncioTestCase):
    def test_dodges_lowest_diving_threat_only(self) -> None:
        agent = ScriptedAgent()

        # Two threats within |x - player_x| <= 1 and y <= 3: lowest y=1.0 is at x=4.4, so dodge EAST.
        state = _make_state(
            player_x=5.0,
            aliens=[
                _make_alien(0, 5.6, 2.5, is_diving=True),
                _make_alien(1, 4.4, 1.0, is_diving=True),
            ],
            valid_actions=[MOVE_WEST, MOVE_EAST, SHOOT],
        )
        self.assertEqual(agent.select_action(state), MOVE_EAST)

        # Diving alien above y=3 is not treated as a dodging threat.
        high_state = _make_state(
            player_x=5.0,
            aliens=[_make_alien(0, 5.0, 3.5, is_diving=True)],
            valid_actions=[MOVE_WEST, MOVE_EAST, SHOOT],
        )
        self.assertEqual(ScriptedAgent().select_action(high_state), SHOOT)

    def test_does_not_move_into_diving_alien_column(self) -> None:
        # Target at x=8.0 wants to move EAST (next_x=6.0), but a low diver at x=7.0 has |6.0 - 7.0| <= 1.
        blocked_state = _make_state(
            player_x=5.0,
            aliens=[
                _make_alien(0, 8.0, 8.0, is_diving=False),
                _make_alien(1, 7.0, 2.0, is_diving=True),
            ],
            valid_actions=[MOVE_WEST, MOVE_EAST],
        )
        self.assertIsNone(ScriptedAgent().select_action(blocked_state))

        # Non-diving or high (y > 3) alien at x=7.0 does not block moving EAST.
        unblocked_state = _make_state(
            player_x=5.0,
            aliens=[
                _make_alien(0, 8.0, 8.0, is_diving=False),
                _make_alien(1, 7.0, 3.1, is_diving=True),
            ],
            valid_actions=[MOVE_WEST, MOVE_EAST],
        )
        self.assertEqual(ScriptedAgent().select_action(unblocked_state), MOVE_EAST)

    def test_hysteresis_preserves_target_within_threshold_and_resets_on_round_or_reset(self) -> None:
        agent = ScriptedAgent()

        # Frame 1: alien 0 is nearest -> target_index=0, round_state=(1, 3).
        self.assertEqual(
            agent.select_action(
                _make_state(
                    player_x=5.0,
                    wave=1,
                    lives=3,
                    aliens=[_make_alien(0, 5.0, 8.0), _make_alien(1, 8.0, 8.0)],
                )
            ),
            SHOOT,
        )
        self.assertEqual(agent.target_index, 0)
        self.assertEqual(agent.round_state, (1, 3))

        # Frame 2 (same wave/lives): alien 0 is 1.25 away vs alien 1 at 1.0 away (diff == 0.25 <= 0.25).
        # Hysteresis keeps target 0 (WEST).
        self.assertEqual(
            agent.select_action(
                _make_state(
                    player_x=5.0,
                    wave=1,
                    lives=3,
                    aliens=[_make_alien(0, 3.75, 8.0), _make_alien(1, 6.0, 8.0)],
                )
            ),
            MOVE_WEST,
        )
        self.assertEqual(agent.target_index, 0)

        # If lives or wave change, hysteresis resets immediately and picks nearest alien 1 (EAST).
        self.assertEqual(
            agent.select_action(
                _make_state(
                    player_x=5.0,
                    wave=1,
                    lives=2,
                    aliens=[_make_alien(0, 3.75, 8.0), _make_alien(1, 6.0, 8.0)],
                )
            ),
            MOVE_EAST,
        )
        self.assertEqual(agent.target_index, 1)
        self.assertEqual(agent.round_state, (1, 2))

        # Re-lock onto alien 0 in (2, 2), then exceed > 0.25 difference -> switches to alien 1 (EAST).
        agent.select_action(
            _make_state(player_x=5.0, wave=2, lives=2, aliens=[_make_alien(0, 5.0, 8.0), _make_alien(1, 8.0, 8.0)])
        )
        self.assertEqual(
            agent.select_action(
                _make_state(
                    player_x=5.0,
                    wave=2,
                    lives=2,
                    aliens=[_make_alien(0, 3.70, 8.0), _make_alien(1, 6.0, 8.0)],
                )
            ),
            MOVE_EAST,
        )
        self.assertEqual(agent.target_index, 1)

        # Explicit reset() also clears target hysteresis.
        agent.select_action(
            _make_state(player_x=5.0, wave=2, lives=2, aliens=[_make_alien(0, 5.0, 8.0), _make_alien(1, 8.0, 8.0)])
        )
        agent.reset()
        self.assertIsNone(agent.target_index)
        self.assertIsNone(agent.round_state)
        self.assertEqual(
            agent.select_action(
                _make_state(
                    player_x=5.0,
                    wave=2,
                    lives=2,
                    aliens=[_make_alien(0, 3.75, 8.0), _make_alien(1, 6.0, 8.0)],
                )
            ),
            MOVE_EAST,
        )

    def test_elapsed_seconds_drop_clears_stale_target_after_live_reset(self) -> None:
        agent = ScriptedAgent()
        s1 = _make_state(
            player_x=5.0,
            wave=1,
            lives=3,
            aliens=[_make_alien(0, 5.0, 8.0), _make_alien(1, 8.0, 8.0)],
        )
        s1["elapsed_seconds"] = 2.0
        self.assertEqual(agent.select_action(s1), SHOOT)
        self.assertEqual(agent.target_index, 0)

        # Simulate live viewer RESET back to wave 1, lives 3 with elapsed_seconds=0.0.
        s2 = _make_state(
            player_x=5.0,
            wave=1,
            lives=3,
            aliens=[_make_alien(0, 3.75, 8.0), _make_alien(1, 6.0, 8.0)],
        )
        s2["elapsed_seconds"] = 0.0
        self.assertEqual(agent.select_action(s2), MOVE_EAST)
        self.assertEqual(agent.target_index, 1)

    async def test_committed_scripted_csv_parity(self) -> None:
        rows = read_episode_csv(REPO_ROOT / "results" / "evaluation" / "test.csv")
        expected = next(row for row in rows if row["policy"] == "scripted" and row["game_seed"] == 2100)
        expected_life_steps = tuple(int(step) for step in expected["life_lost_steps"].split(";") if step)

        sync_result = run_episode_sync(ScriptedAgent(), 2100, max_steps=expected["max_steps"])
        async_result = await run_episode(ScriptedAgent(), 2100, max_steps=expected["max_steps"])
        self.assertEqual(sync_result, async_result)
        self.assertEqual(
            sync_result,
            EpisodeResult(
                game_seed=2100,
                score=expected["score"],
                waves_cleared=expected["waves_cleared"],
                lives_lost=expected["lives_lost"],
                steps=expected["steps"],
                stop_reason=expected["stop_reason"],
                first_life_lost_step=expected["first_life_lost_step"],
                life_lost_steps=expected_life_steps,
            ),
        )

    def test_main_cli_parsing_with_mocked_run(self) -> None:
        captured: list[ScriptedAgent] = []

        async def fake_run(self: ScriptedAgent) -> None:
            captured.append(self)

        with patch.object(ScriptedAgent, "run", fake_run):
            with patch.object(sys, "argv", ["scripted_agent"]):
                scripted_agent.main()
            with patch.object(sys, "argv", ["scripted_agent", "-u", "ws://127.0.0.1:8888/ws"]):
                scripted_agent.main()
            with patch.object(sys, "argv", ["scripted_agent", "--uri", "ws://example.invalid:7777/ws"]):
                scripted_agent.main()

        self.assertEqual(len(captured), 3)
        self.assertEqual(captured[0].server_uri, scripted_agent.DEFAULT_SERVER_URI)
        self.assertEqual(captured[1].server_uri, "ws://127.0.0.1:8888/ws")
        self.assertEqual(captured[2].server_uri, "ws://example.invalid:7777/ws")


if __name__ == "__main__":
    unittest.main()
