__author__ = "Mário Antunes"
__version__ = "1.0.0"
__email__ = "mario.antunes@ua.pt"
__status__ = "Development"

import contextlib
import io
import unittest

from aigf import interface

from server.server import VIEWER_DIR, SpaceInvadersGameServer, parse_args


class TestServer(unittest.TestCase):
    def test_defaults(self):
        args = parse_args([])
        self.assertEqual((args.host, args.port, args.seed, args.fps), ("0.0.0.0", 8765, None, 30))

    def test_seed_short_and_long(self):
        self.assertEqual(parse_args(["-s", "5"]).seed, 5)
        self.assertEqual(parse_args(["--seed", "9"]).seed, 9)

    def test_server_definition(self):
        srv = SpaceInvadersGameServer(seed=1, fps=20)
        self.assertTrue(srv.is_real_time)
        self.assertEqual(srv.fps, 20)
        self.assertEqual(srv.game.seed, 1)
        self.assertEqual(srv.static_dirs, [str(VIEWER_DIR)])
        self.assertTrue((VIEWER_DIR / "index.html").is_file())
        self.assertEqual(srv.get_setup_payload(), {"width": 11, "height": 11})

    def test_parse_args_default_speed(self):
        args = parse_args([])
        self.assertEqual(args.speed, 1)
        self.assertEqual(parse_args(["--speed", "4"]).speed, 4)

    def test_parse_args_rejects_non_positive_speed_and_fps(self):
        for argv in (["--speed", "0"], ["--fps", "0"], ["--speed", "-1"], ["--fps", "-2"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(argv)

    def test_server_rejects_non_positive_fps_and_speed(self):
        for kwargs in ({"fps": 0}, {"fps": -1}, {"speed": 0}, {"speed": -2}, {"seed": -1}, {"speed": 3}, {"speed": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    SpaceInvadersGameServer(**kwargs)

    def test_parse_args_rejects_negative_seed_and_unsupported_speeds(self):
        for argv in (["--seed", "-1"], ["-s", "-5"], ["--speed", "3"], ["--speed", "16"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(argv)


class TestServerLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_start_sim_resets_after_game_over_and_resumes_when_paused(self):
        srv = SpaceInvadersGameServer(seed=42, fps=30)
        await srv.on_player_connect(1)
        srv.game.game_over = True
        await srv.tick(1 / 30)
        self.assertEqual(srv.state, interface.GameState.LOBBY)
        self.assertTrue(srv.game.game_over)

        # Starting after Game Over resets the match instead of re-triggering Game Over.
        await srv.on_start_sim()
        self.assertEqual(srv.state, interface.GameState.RUNNING)
        self.assertFalse(srv.game.game_over)
        self.assertEqual((srv.game.lives, srv.game.score, srv.game.time_elapsed), (3, 0, 0.0))
        await srv.tick(1 / 30)
        self.assertEqual(srv.state, interface.GameState.RUNNING)
        self.assertFalse(srv.game.game_over)

        # Pausing mid-game and restarting preserves in-progress score and elapsed time.
        srv.game.score = 120
        elapsed = srv.game.time_elapsed
        srv.state = interface.GameState.LOBBY
        await srv.on_start_sim()
        self.assertEqual(srv.state, interface.GameState.RUNNING)
        self.assertEqual(srv.game.score, 120)
        self.assertEqual(srv.game.time_elapsed, elapsed)


if __name__ == "__main__":
    unittest.main()
