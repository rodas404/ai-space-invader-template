"""Check that the offline simulation and server replay the same game."""

import unittest
from typing import Any

from agents.scripted_agent import ScriptedAgent
from experiments.episode import run_episode
from server.server import SpaceInvadersGameServer, VIEWER_PLAYER_ID


class RecordingAgent(ScriptedAgent):
    def __init__(self) -> None:
        super().__init__()
        self.trace: list[tuple[dict[str, Any], dict[str, str] | None]] = []

    async def deliberate(self) -> dict[str, str] | None:
        if self.current_state is None:
            raise RuntimeError("The recorder needs a game state.")
        action = await super().deliberate()
        self.trace.append((self.current_state, action))
        return action


class TestEpisodeParity(unittest.IsolatedAsyncioTestCase):
    async def test_server_replays_offline_episode_at_both_speeds(self) -> None:
        """Replay the recorded actions and compare the public state every frame."""
        for seed in (0, 7, 42):
            agent = RecordingAgent()
            result = await run_episode(agent, seed, max_steps=1200)
            for speed in (1, 4):
                with self.subTest(seed=seed, speed=speed):
                    server = SpaceInvadersGameServer(seed=seed, speed=speed)
                    await server.on_player_connect(1)
                    self.assertEqual(server.fps, 30 * speed)
                    initial_lives = server.game.lives
                    for state, action in agent.trace:
                        self.assertEqual(server.game.get_state(), state)
                        if action is not None:
                            await server.process_action(1, action)
                        await server.tick(1 / server.fps)

                    self.assertAlmostEqual(server.game.time_elapsed, result.steps / 30)
                    self.assertEqual(server.game.score, result.score)
                    self.assertEqual(server.game.wave - 1, result.waves_cleared)
                    self.assertEqual(initial_lives - server.game.lives, result.lives_lost)
                    self.assertEqual(server.game.game_over, result.stop_reason == "game_over")

    async def test_viewer_speed_preserves_the_physics_step(self) -> None:
        server = SpaceInvadersGameServer(seed=42)
        await server.on_player_connect(1)

        for speed in (4, 8, 2, 1):
            await server.process_action(0, {"action": "set_speed", "speed": speed})
            self.assertEqual(server.get_state()["speed"], speed)
            self.assertEqual(server.fps, 30 * speed)
            await server.tick(1 / server.fps)

        self.assertAlmostEqual(server.get_state()["elapsed_seconds"], 4 / 30)
        await server.process_action(1, {"action": "set_speed", "speed": 8})
        await server.process_action(0, {"action": "set_speed", "speed": 99})
        self.assertEqual(server.speed, 1)

        await server.on_reset_sim()
        self.assertEqual(server.get_state()["elapsed_seconds"], 0)

    async def test_get_state_includes_supported_speeds(self) -> None:
        server = SpaceInvadersGameServer(seed=42)
        self.assertEqual(server.get_state()["speeds"], [1, 2, 4, 8])

    async def test_tick_uses_fixed_physics_timestep_regardless_of_dt(self) -> None:
        for speed in (1, 4):
            with self.subTest(speed=speed):
                server = SpaceInvadersGameServer(seed=42, speed=speed)
                await server.on_player_connect(1)
                await server.tick(99.0)
                self.assertAlmostEqual(server.game.time_elapsed, 1 / 30)
                self.assertAlmostEqual(server.get_state()["elapsed_seconds"], 1 / 30)

    async def test_set_speed_in_lobby_sets_dirty_state_and_validates_inputs(self) -> None:
        server = SpaceInvadersGameServer(seed=42)
        self.assertFalse(server.consume_dirty_state())

        await server.process_action(VIEWER_PLAYER_ID, {"action": "set_speed", "speed": 4})
        self.assertEqual(server.speed, 4)
        self.assertEqual(server.fps, 120)
        self.assertTrue(server.consume_dirty_state())
        self.assertFalse(server.consume_dirty_state())

        for player_id, bad_speed in (
            (VIEWER_PLAYER_ID, 99),
            (VIEWER_PLAYER_ID, 0),
            (VIEWER_PLAYER_ID, True),
            (VIEWER_PLAYER_ID, "2"),
            (VIEWER_PLAYER_ID, None),
            (1, 2),
        ):
            with self.subTest(player_id=player_id, bad_speed=bad_speed):
                await server.process_action(player_id, {"action": "set_speed", "speed": bad_speed})
                self.assertEqual(server.speed, 4)
                self.assertEqual(server.fps, 120)
                self.assertFalse(server.consume_dirty_state())
