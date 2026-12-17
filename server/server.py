__author__ = "Mário Antunes"
__version__ = "1.0.0"
__email__ = "mario.antunes@ua.pt"
__status__ = "Development"

import argparse
import asyncio
import logging
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import websockets
from aigf import interface
from aigf.main import handler, process_request
from aigf.manager import ConnectionManager

from . import logic

logging.basicConfig(level=logging.INFO, format="%(asctime)s - SPACE_INVADERS - %(levelname)s - %(message)s")
logging.getLogger("websockets").setLevel(logging.WARNING)
log = logging.getLogger("space_invaders")

VIEWER_DIR = Path(__file__).resolve().parent / "viewer"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765
DEFAULT_FPS = 30
VIEWER_SPEEDS = (1, 2, 4, 8)
VIEWER_PLAYER_ID = 0
IDLE_POLL_INTERVAL = 0.05


class SpaceInvadersGameServer(interface.GameInterface):
    """
    Space Invaders game server implementation using the AI Game Framework.
    """

    def __init__(self, seed: int | None = None, fps: int = DEFAULT_FPS, *, speed: int = 1) -> None:
        """Creates the server.

        Args:
            seed: Seed of the game random generator; ``None`` uses system entropy.
            fps: Simulation frames per second.
            speed: Initial viewer playback speed multiplier.
        """
        if seed is not None and seed < 0:
            raise ValueError("seed must be nonnegative")
        if fps < 1:
            raise ValueError("fps must be at least 1")
        if type(speed) is not int or speed not in VIEWER_SPEEDS:
            raise ValueError(f"speed must be one of {VIEWER_SPEEDS}")
        super().__init__(is_real_time=True, fps=fps * speed, static_dirs=[str(VIEWER_DIR)])
        self.speed = speed
        self.game = logic.SpaceInvaders(fps=fps, seed=seed)
        self.player_id: int | None = None
        self._state_dirty = False

    async def on_player_connect(self, player_id: int) -> None:
        log.info(f"Player {player_id} connected.")
        if self.player_id is None:
            self.player_id = player_id
            self.state = interface.GameState.RUNNING
        else:
            log.warning(f"Extra player {player_id} connected. Only one player supported.")

    async def on_player_disconnect(self, player_id: int) -> None:
        log.info(f"Player {player_id} disconnected.")
        if self.player_id == player_id:
            self.player_id = None
            self.state = interface.GameState.LOBBY
            self.game.reset_game()

    async def on_start_sim(self) -> None:
        """
        Only start the simulation if an agent is connected.
        """
        if self.player_id is not None:
            if self.game.game_over:
                self.game.reset_game()
            self.state = interface.GameState.RUNNING
        else:
            log.warning("Cannot start simulation: no agent connected.")

    async def on_reset_sim(self) -> None:
        """
        Natively called by the framework when a RESET command is received.
        """
        self.game.reset_game()
        self.state = interface.GameState.LOBBY

    async def process_action(self, player_id: int, action: dict[str, Any]) -> None:
        log.debug(f"Processing action from {player_id}: {action}")

        if player_id == VIEWER_PLAYER_ID and action.get("action") == "set_speed":
            speed = action.get("speed")
            if type(speed) is int and speed in VIEWER_SPEEDS:
                self.speed = speed
                self.fps = self.game.fps * speed
                self._state_dirty = True
            return

        # System/Frontend commands (like start_sim, stop_sim, reset_sim)
        # are handled natively by the new framework scaffolding.

        # Player actions
        if self.state == interface.GameState.RUNNING and player_id == self.player_id:
            act_type = action.get("action")
            if act_type == "move":
                direction = action.get("direction")
                if isinstance(direction, str):
                    self.game.move_player(direction)
            elif act_type == "shoot":
                self.game.shoot_laser()

    def consume_dirty_state(self) -> bool:
        """Returns whether state changed outside ticks and resets the dirty flag."""
        dirty = self._state_dirty
        self._state_dirty = False
        return dirty

    async def tick(self, dt: float) -> None:
        if self.state == interface.GameState.RUNNING and self.player_id is not None:
            # Simulation physics use a fixed 1 / game.fps timestep independent of viewer playback speed.
            self.game.update(1 / self.game.fps)
            self._state_dirty = False
            if self.game.game_over:
                log.info("Game Over!")
                self.state = interface.GameState.LOBBY

    def get_state(self) -> dict[str, Any]:
        state = self.game.get_state()
        state["player_id"] = self.player_id
        state["speed"] = self.speed
        state["speeds"] = list(VIEWER_SPEEDS)
        state["elapsed_seconds"] = self.game.time_elapsed
        return state

    def get_setup_payload(self) -> dict[str, Any]:
        return {
            "width": self.game.width,
            "height": self.game.height
        }

async def serve_game(server: SpaceInvadersGameServer, host: str, port: int) -> None:
    """Runs the WebSocket/HTTP server and real-time simulation loop."""
    # Bypass aigf.main.run_app(): its game_loop computes dt = 1.0 / game_instance.fps
    # once outside the loop, so it would ignore dynamic server.fps speed changes.
    manager = ConnectionManager(server)
    handle_client = partial(handler, game_instance=server, manager=manager)
    serve_http = partial(process_request, game_instance=server)
    clock = asyncio.get_running_loop()

    async with websockets.serve(handle_client, host, port, process_request=serve_http):
        log.info("Serving Space Invaders on %s:%s", host, port)
        while True:
            started = clock.time()
            if server.state == interface.GameState.RUNNING:
                interval = 1 / server.fps
                await server.tick(interval)
                await manager.broadcast_all()
                server.consume_dirty_state()
                await asyncio.sleep(max(0.0, interval - (clock.time() - started)))
            else:
                if server.consume_dirty_state():
                    await manager.broadcast_all()
                await asyncio.sleep(IDLE_POLL_INTERVAL)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses the command line.

    Args:
        argv: Arguments to parse; ``None`` reads ``sys.argv``.

    Returns:
        The parsed options: host, port, seed, fps and speed.
    """
    parser = argparse.ArgumentParser(description="Space Invaders Game Server")
    parser.add_argument("--host", "-H", type=str, default=DEFAULT_HOST, help="Host address")
    parser.add_argument("--port", "-p", type=int, default=DEFAULT_PORT, help="Port to run on")
    parser.add_argument("--seed", "-s", type=int, default=None, help="Random seed (default: system random)")
    parser.add_argument("--fps", "-f", type=int, default=DEFAULT_FPS, help="Simulation frames per second")
    parser.add_argument("--speed", type=int, default=1, help="Playback multiplier (default: 1)")
    args = parser.parse_args(argv)
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.fps < 1:
        parser.error("--fps must be at least 1")
    if args.speed not in VIEWER_SPEEDS:
        parser.error(f"--speed must be one of {VIEWER_SPEEDS}")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """Runs the game server and its web viewer until interrupted."""
    args = parse_args(argv)
    if args.seed is None:
        log.info("No seed given: using system random.")
    else:
        log.info(f"Using seed {args.seed}.")
    server = SpaceInvadersGameServer(seed=args.seed, fps=args.fps, speed=args.speed)
    try:
        asyncio.run(serve_game(server, args.host, args.port))
    except KeyboardInterrupt:
        log.info("Server terminated by user.")


if __name__ == "__main__":
    main()
